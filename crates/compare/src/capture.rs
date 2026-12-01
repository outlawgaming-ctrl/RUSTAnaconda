//! Which frames a run saves, and the file names both the capturing run and
//! the comparison use, so two builds' capture folders line up frame by frame.

use crate::{diff, load_png, save_blink, save_png, side_by_side, Image, Tolerance};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Switch that lists the frames to save.
pub const FRAMES_SWITCH: &str = "ANACONDA_CAPTURE_FRAMES";
/// Switch that names the folder they are saved in.
pub const DIR_SWITCH: &str = "ANACONDA_CAPTURE_DIR";

/// The frames to save and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureSpec {
    pub frames: BTreeSet<u64>,
    pub dir: PathBuf,
}

impl CaptureSpec {
    /// Builds a spec from the `ANACONDA_CAPTURE_FRAMES` list ("100,200,300")
    /// and `ANACONDA_CAPTURE_DIR`. `None` when no frames are asked for.
    pub fn parse(frames: Option<&str>, dir: Option<&str>) -> Result<Option<CaptureSpec>, String> {
        let Some(list) = frames else {
            return Ok(None);
        };
        let frames = list
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<u64>()
                    .map_err(|_| format!("{FRAMES_SWITCH}: {s:?} is not a frame number"))
            })
            .collect::<Result<BTreeSet<_>, _>>()?;
        if frames.is_empty() {
            return Ok(None);
        }
        let dir = dir.ok_or(format!("{FRAMES_SWITCH} is set but {DIR_SWITCH} is not"))?;
        Ok(Some(CaptureSpec {
            frames,
            dir: PathBuf::from(dir),
        }))
    }

    /// The switch values that ask a run for this capture: the inverse of
    /// [`Self::parse`], for a program that starts another one (the
    /// regression runner).
    pub fn switch_values(&self) -> [(&'static str, String); 2] {
        let frames: Vec<String> = self.frames.iter().map(u64::to_string).collect();
        [
            (FRAMES_SWITCH, frames.join(",")),
            (DIR_SWITCH, self.dir.to_string_lossy().into_owned()),
        ]
    }

    /// Whether frame `n` is saved.
    pub fn wants(&self, n: u64) -> bool {
        self.frames.contains(&n)
    }

    /// Saves frame `n` if it is wanted. Returns the file written.
    pub fn save(&self, n: u64, image: &Image) -> Result<Option<PathBuf>, String> {
        if !self.wants(n) {
            return Ok(None);
        }
        std::fs::create_dir_all(&self.dir).map_err(|e| format!("{}: {e}", self.dir.display()))?;
        let path = self.dir.join(frame_file_name(n));
        save_png(&path, image)?;
        Ok(Some(path))
    }
}

/// Width of the zero-padded frame number in file names, so names sort in
/// frame order for any run under a million frames.
const FRAME_DIGITS: usize = 6;

/// The file name of captured frame `n`.
pub fn frame_file_name(n: u64) -> String {
    format!("frame-{n:0FRAME_DIGITS$}.png")
}

/// Milliseconds each image shows in a blink picture, unless asked otherwise.
pub const DEFAULT_BLINK_MS: u16 = 500;

/// The result of comparing one frame of two builds.
#[derive(Clone, Debug, PartialEq)]
pub enum FrameResult {
    /// Both builds saved it; `bad_fraction` is the share of pixels outside
    /// the tolerance.
    Compared {
        name: String,
        pass: bool,
        bad_fraction: f64,
        /// Largest per-channel difference anywhere in the frame.
        max_channel_delta: u8,
        /// `a | b | diff` side by side, when pictures were asked for.
        sheet: Option<PathBuf>,
    },
    /// Only one build saved it, or it could not be read.
    Missing { name: String, why: String },
}

impl FrameResult {
    pub fn passes(&self) -> bool {
        matches!(self, FrameResult::Compared { pass: true, .. })
    }

    /// The frame's file name.
    pub fn name(&self) -> &str {
        match self {
            FrameResult::Compared { name, .. } | FrameResult::Missing { name, .. } => name,
        }
    }
}

/// Compares every captured frame in `a` with the frame of the same name in
/// `b` (frame N of two builds). A frame in only one folder is a failure.
///
/// With `pictures`, each compared frame also gets `<frame>.sheet.png`
/// (`a | b | diff`) and `<frame>.blink.png` there; failing to write them is
/// an error, since the caller asked for them.
pub fn compare_dirs(
    a: &Path,
    b: &Path,
    tol: &Tolerance,
    pictures: Option<&Path>,
) -> Result<Vec<FrameResult>, String> {
    let mut names = frame_names(a)?;
    names.extend(frame_names(b)?);
    names
        .into_iter()
        .map(|name| {
            let pair = load_png(&a.join(&name)).and_then(|x| Ok((x, load_png(&b.join(&name))?)));
            let (x, y) = match pair {
                Ok(pair) => pair,
                Err(why) => return Ok(FrameResult::Missing { name, why }),
            };
            let d = match diff(&x, &y, tol.channel) {
                Ok(d) => d,
                Err(why) => return Ok(FrameResult::Missing { name, why }),
            };
            let sheet = match pictures {
                Some(dir) => Some(save_pictures(dir, &name, &x, &y, &d.image)?),
                None => None,
            };
            Ok(FrameResult::Compared {
                pass: d.passes(tol),
                bad_fraction: d.bad_fraction(),
                max_channel_delta: d.max_channel_delta,
                sheet,
                name,
            })
        })
        .collect()
}

/// Writes the sheet and blink pictures of frame `name`; returns the sheet.
fn save_pictures(
    dir: &Path,
    name: &str,
    a: &Image,
    b: &Image,
    diff_image: &Image,
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let stem = name.strip_suffix(".png").unwrap_or(name);
    let sheet = dir.join(format!("{stem}.sheet.png"));
    save_png(&sheet, &side_by_side(&[a, b, diff_image]))?;
    save_blink(
        &dir.join(format!("{stem}.blink.png")),
        a,
        b,
        DEFAULT_BLINK_MS,
    )?;
    Ok(sheet)
}

fn frame_names(dir: &Path) -> Result<BTreeSet<String>, String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut names = BTreeSet::new();
    for entry in entries {
        let name = entry
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .file_name()
            .to_string_lossy()
            .into_owned();
        if name.starts_with("frame-") && name.ends_with(".png") {
            names.insert(name);
        }
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("anaconda-capture-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn parse_spec() {
        assert_eq!(CaptureSpec::parse(None, Some("d")).unwrap(), None);
        assert_eq!(CaptureSpec::parse(Some(" , "), None).unwrap(), None);
        let s = CaptureSpec::parse(Some("30, 10,30"), Some("out"))
            .unwrap()
            .unwrap();
        assert_eq!(s.frames.into_iter().collect::<Vec<_>>(), [10, 30]);
        assert!(CaptureSpec::parse(Some("10"), None).is_err());
        assert!(CaptureSpec::parse(Some("ten"), Some("d")).is_err());
    }

    #[test]
    fn switch_values_parse_back_to_the_same_spec() {
        let spec = CaptureSpec {
            frames: [0, 7, 300].into(),
            dir: PathBuf::from("caps"),
        };
        let [(f_name, frames), (d_name, dir)] = spec.switch_values();
        assert_eq!((f_name, d_name), (FRAMES_SWITCH, DIR_SWITCH));
        assert_eq!(frames, "0,7,300");
        assert_eq!(
            CaptureSpec::parse(Some(&frames), Some(&dir)).unwrap(),
            Some(spec)
        );
    }

    #[test]
    fn names_sort_in_frame_order() {
        assert_eq!(frame_file_name(42), "frame-000042.png");
        assert!(frame_file_name(9) < frame_file_name(10));
    }

    #[test]
    fn saves_only_wanted_frames_and_compares_two_runs() {
        let (a, b) = (temp_dir("a"), temp_dir("b"));
        let spec = |dir: &Path| CaptureSpec {
            frames: [1, 2].into(),
            dir: dir.to_path_buf(),
        };
        let grey = Image::filled(4, 4, [9, 9, 9, 255]);
        let red = Image::filled(4, 4, [255, 0, 0, 255]);
        for n in 0..3 {
            spec(&a).save(n, &grey).unwrap();
            spec(&b).save(n, if n == 2 { &red } else { &grey }).unwrap();
        }
        assert!(!a.join(frame_file_name(0)).exists());
        // An extra frame only build b has.
        save_png(&b.join(frame_file_name(7)), &grey).unwrap();

        let results = compare_dirs(&a, &b, &Tolerance::default(), None).unwrap();
        let summary: Vec<_> = results
            .iter()
            .map(|r| match r {
                FrameResult::Compared { name, pass, .. } => (name.as_str(), *pass),
                FrameResult::Missing { name, .. } => (name.as_str(), false),
            })
            .collect();
        assert_eq!(
            summary,
            [
                ("frame-000001.png", true),
                ("frame-000002.png", false),
                ("frame-000007.png", false)
            ]
        );
        assert!(matches!(results[2], FrameResult::Missing { .. }));
        assert!(results
            .iter()
            .all(|r| !matches!(r, FrameResult::Compared { sheet: Some(_), .. })));
        std::fs::remove_dir_all(a).unwrap();
        std::fs::remove_dir_all(b).unwrap();
    }

    #[test]
    fn pictures_are_written_when_asked_for() {
        let (a, b, pics) = (temp_dir("pa"), temp_dir("pb"), temp_dir("pp"));
        let grey = Image::filled(4, 4, [9, 9, 9, 255]);
        let mut changed = grey.clone();
        changed.set_pixel(1, 1, [200, 9, 9, 255]);
        for (dir, img) in [(&a, &grey), (&b, &changed)] {
            std::fs::create_dir_all(dir).unwrap();
            save_png(&dir.join(frame_file_name(3)), img).unwrap();
        }
        let results = compare_dirs(&a, &b, &Tolerance::default(), Some(&pics)).unwrap();
        let FrameResult::Compared {
            pass,
            max_channel_delta,
            sheet: Some(sheet),
            ..
        } = &results[0]
        else {
            panic!("{results:?}");
        };
        assert!(!pass);
        assert_eq!(*max_channel_delta, 200 - 9);
        assert_eq!(sheet, &pics.join("frame-000003.sheet.png"));
        let sheet = load_png(sheet).unwrap();
        assert_eq!((sheet.width, sheet.height), (4 * 3 + 2 * crate::GAP, 4));
        assert!(pics.join("frame-000003.blink.png").is_file());
        for d in [a, b, pics] {
            std::fs::remove_dir_all(d).unwrap();
        }
    }
}
