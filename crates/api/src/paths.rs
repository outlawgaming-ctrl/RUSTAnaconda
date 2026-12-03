//! Where the title's file paths live in the player's game folder (§5 step 8,
//! `ANACONDA_GAME_DIR`). The console mounts the title's package as drive
//! `G:`, so `G:\a\b` is `<game dir>\a\b`. A path that leaves the folder
//! (`..`), or names no packaged file, maps to nothing.

use std::path::{Component, Path, PathBuf};

/// The drive the console mounts the title's package as.
const PACKAGE_DRIVE: char = 'G';

/// The file under `root` that the title's `path` names, or `None`.
// shortcut: only the package drive is mapped; the engine's own mount
// prefixes ("name:\") map once the game folder's layout shows where they go.
pub fn game_path(path: &str, root: &Path) -> Option<PathBuf> {
    let path = path.strip_prefix(r"\\?\").unwrap_or(path);
    let mut chars = path.chars();
    let drive = chars.next()?;
    let rest = chars.as_str().strip_prefix(':')?;
    if !drive.eq_ignore_ascii_case(&PACKAGE_DRIVE) {
        return None;
    }
    let mut mapped = root.to_path_buf();
    for part in rest
        .split(['\\', '/'])
        .filter(|p| !p.is_empty() && *p != ".")
    {
        // Only plain names: never `..`, a drive or a root that would leave
        // the game folder.
        match Path::new(part).components().collect::<Vec<_>>()[..] {
            [Component::Normal(name)] if part != ".." && !part.contains(':') => mapped.push(name),
            _ => return None,
        }
    }
    Some(mapped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PathBuf {
        PathBuf::from("game")
    }

    #[test]
    fn the_package_drive_is_the_game_folder() {
        let want = root().join("data").join("a.bin");
        assert_eq!(game_path(r"G:\data\a.bin", &root()), Some(want.clone()));
        assert_eq!(game_path(r"g:/data//a.bin", &root()), Some(want.clone()));
        assert_eq!(game_path(r"\\?\G:\data\.\a.bin", &root()), Some(want));
        assert_eq!(game_path(r"G:\", &root()), Some(root()));
    }

    #[test]
    fn other_drives_and_relative_paths_map_to_nothing() {
        assert_eq!(game_path(r"C:\Windows\a.dll", &root()), None);
        assert_eq!(game_path(r"data\a.bin", &root()), None);
        assert_eq!(game_path(r"pak:\a.bin", &root()), None);
        assert_eq!(game_path("", &root()), None);
    }

    #[test]
    fn a_path_never_leaves_the_game_folder() {
        assert_eq!(game_path(r"G:\..\secret.txt", &root()), None);
        assert_eq!(game_path(r"G:\data\..\..\x", &root()), None);
        assert_eq!(game_path(r"G:\C:\x", &root()), None);
    }
}
