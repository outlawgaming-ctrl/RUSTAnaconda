//! Bakes the source commit into the host as `HOST_BUILD_ID` (read by
//! `anaconda_host::BUILD`), so every run log and measurement summary says
//! which build produced it. The name has no `ANACONDA_` prefix on purpose:
//! it is set at build time, not a switch read from the run's environment.

use std::process::Command;

/// Hex digits of the commit hash kept in the id: unique in practice and
/// short enough for every log line.
const SHORT_HASH_ARG: &str = "--short=12";

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    let id = match git(&["rev-parse", SHORT_HASH_ARG, "HEAD"]) {
        Some(c) => {
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"])
                .is_some_and(|s| !s.is_empty());
            format!("{c}{}", if dirty { "-dirty" } else { "" })
        }
        // A source tarball has no git: say so rather than fail the build.
        None => "unknown".into(),
    };
    println!("cargo:rustc-env=HOST_BUILD_ID={id}");
    // Rebuild the id when HEAD moves or tracked sources change (edits
    // before `git add` touch no git file). --git-path also resolves linked
    // worktrees; a missing path would make cargo rerun every build.
    for f in ["HEAD", "index", "packed-refs"] {
        rerun(git(&["rev-parse", "--git-path", f]));
    }
    if let Some(r) = git(&["symbolic-ref", "-q", "HEAD"]) {
        rerun(git(&["rev-parse", "--git-path", &r]));
    }
    if let Some(top) = git(&["rev-parse", "--show-toplevel"]) {
        for d in ["crates", "tools"] {
            rerun(Some(format!("{top}/{d}")));
        }
    }
}

fn rerun(path: Option<String>) {
    if let Some(p) = path.filter(|p| std::path::Path::new(p).exists()) {
        let p = std::fs::canonicalize(&p).map_or(p, |c| c.display().to_string());
        println!("cargo:rerun-if-changed={p}");
    }
}
