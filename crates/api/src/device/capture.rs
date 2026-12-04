//! The frames a title run saves (docs/shader-draw-form.md §9.9 step 12,
//! first-draw PR L): at the present-like call (queue slot 32) of a frame
//! `ANACONDA_CAPTURE_FRAMES` lists, the run's GPU reads back the frame's
//! shown target ([`GpuMemory::frame`]) and it is saved as a PNG under
//! `ANACONDA_CAPTURE_DIR`, a folder outside the repository (DATA-RULES).
//! The shown target is a stand-in until the present-like call is read,
//! counted `Hatch::PresentFallback` for each frame saved; a target that
//! cannot be read is counted `Hatch::CopySkipped`.

use anaconda_compare::capture::CaptureSpec;
use anaconda_compare::Image;
use anaconda_measure::{Hatch, HatchTally};
use anaconda_memory::GpuMemory;
use anaconda_native::with_run;
use std::path::PathBuf;
use std::sync::OnceLock;

/// The run's capture, set once before the title starts.
static SPEC: OnceLock<CaptureSpec> = OnceLock::new();

/// Saves the frames `spec` lists in a title run. Only the first call
/// counts: a run captures once.
pub fn capture_frames(spec: CaptureSpec) {
    if SPEC.set(spec).is_err() {
        eprintln!("[graphics] capture: already set, the later capture is ignored");
    }
}

/// Called at each present-like call, which ends `frame`: saves it when the
/// run's capture lists it.
pub(super) fn presented(frame: u64) {
    let Some(spec) = SPEC.get() else {
        return;
    };
    with_run(|run| {
        if let Some(gpu) = run.gpu() {
            save(spec, frame, gpu, &run.hatches);
        }
    });
}

/// Saves `frame`, if `spec` lists it, from what `gpu` reads back,
/// counting in `hatches`, and logs the outcome. The file written, if any.
fn save(
    spec: &CaptureSpec,
    frame: u64,
    gpu: &dyn GpuMemory,
    hatches: &HatchTally,
) -> Option<PathBuf> {
    if !spec.wants(frame) {
        return None;
    }
    let shown = match gpu.frame() {
        None => {
            eprintln!("[graphics] capture: frame {frame}: no target drawn, nothing saved");
            return None;
        }
        Some(Err(e)) => {
            hatches.add(Hatch::CopySkipped);
            eprintln!("[graphics] capture: frame {frame}: not read back: {e}");
            return None;
        }
        Some(Ok(shown)) => shown,
    };
    hatches.add(Hatch::PresentFallback);
    let image = Image {
        width: shown.width,
        height: shown.height,
        rgba: shown.rgba,
    };
    match spec.save(frame, &image) {
        Ok(path) => {
            if let Some(path) = &path {
                eprintln!(
                    "[graphics] capture: frame {frame}: {}x{} saved to {}",
                    image.width,
                    image.height,
                    path.display()
                );
            }
            path
        }
        Err(e) => {
            eprintln!("[graphics] capture: frame {frame}: not saved: {e}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_memory::list::replay::Frame;
    use std::collections::BTreeSet;

    /// A GPU whose shown target reads back as `shown`.
    #[derive(Debug)]
    struct Shows(Option<Result<Frame, String>>);

    impl GpuMemory for Shows {
        fn commit(&self, _address: u64, _len: u64) -> Result<(), String> {
            Ok(())
        }

        fn frame(&self) -> Option<Result<Frame, String>> {
            self.0.clone()
        }
    }

    #[test]
    fn a_listed_frame_is_saved_from_the_shown_target_and_counted() {
        let dir = std::env::temp_dir().join(format!("anaconda-capture-{}", std::process::id()));
        let spec = CaptureSpec {
            frames: BTreeSet::from([2]),
            dir: dir.clone(),
        };
        let hatches = HatchTally::new();
        let red = Frame {
            width: 2,
            height: 1,
            rgba: vec![255, 0, 0, 255, 255, 0, 0, 255],
        };
        let saved = save(&spec, 2, &Shows(Some(Ok(red))), &hatches).unwrap();
        let back = anaconda_compare::load_png(&saved).unwrap();
        assert_eq!((back.width, back.height), (2, 1));
        assert_eq!(back.rgba, [255, 0, 0, 255, 255, 0, 0, 255]);
        assert_eq!(hatches.get(Hatch::PresentFallback), 1);

        // A frame not listed, a GPU that drew nothing and a target that
        // cannot be read save nothing; only the last is a skipped copy.
        let red = Frame {
            width: 1,
            height: 1,
            rgba: vec![255, 0, 0, 255],
        };
        assert_eq!(save(&spec, 3, &Shows(Some(Ok(red))), &hatches), None);
        assert_eq!(save(&spec, 2, &Shows(None), &hatches), None);
        let unread = Shows(Some(Err("format 10".into())));
        assert_eq!(save(&spec, 2, &unread, &hatches), None);
        assert_eq!(hatches.get(Hatch::CopySkipped), 1);
        assert_eq!(hatches.get(Hatch::PresentFallback), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
