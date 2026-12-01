//! Which frames a run saves, and the file names both the capturing run and
//! the comparison use, so two builds' capture folders line up frame by frame.

use crate::{diff, load_png, save_png, Image, Tolerance};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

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
                    .map_err(|_| format!("ANACONDA_CAPTURE_FRAMES: {s:?} is not a frame number"))
            })
            .collect::<Result<BTreeSet<_>, _>>()?;
        if frames.is_empty() {
            return Ok(None);
        }
        let dir = dir.ok_or("ANACONDA_CAPTURE_FRAMES is set but ANACONDA_CAPTURE_DIR is not")?;
        Ok(Some(CaptureSpec {
            frames,
            dir: PathBuf::from(dir),
        }))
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

/// The result of comparing one frame of two builds.
#[derive(Clone, Debug, PartialEq)]
pub enum FrameResult {
    /// Both builds saved it; `bad_fraction` is the share of pixels outside
    /// the tolerance.
    Compared {
        name: String,
        pass: bool,
        bad_fraction: f64,
    },
    /// Only one build saved it, or it could not be read.
    Missing { name: String, why: String },
}

impl FrameResult {
    pub fn passes(&self) -> bool {
        matches!(self, FrameResult::Compared { pass: true, .. })
    }
}

/// Compares every captured frame in `a` with the frame of the same name in
/// `b` (frame N of two builds). A frame in only one folder is a failure.
pub fn compare_dirs(a: &Path, b: &Path, tol: &Tolerance) -> Result<Vec<FrameResult>, String> {
    let mut names = frame_names(a)?;
    names.extend(frame_names(b)?);
    Ok(names
        .into_iter()
        .map(|name| {
            let pair = load_png(&a.join(&name)).and_then(|x| Ok((x, load_png(&b.join(&name))?)));
            match pair.and_then(|(x, y)| diff(&x, &y, tol.channel)) {
                Ok(d) => FrameResult::Compared {
                    pass: d.passes(tol),
                    bad_fraction: d.bad_fraction(),
                    name,
                },
                Err(why) => FrameResult::Missing { name, why },
            }
        })
        .collect())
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

        let results = compare_dirs(&a, &b, &Tolerance::default()).unwrap();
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
        std::fs::remove_dir_all(a).unwrap();
        std::fs::remove_dir_all(b).unwrap();
    }
}
