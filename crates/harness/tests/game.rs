//! Checks against the player's own game folder. Skipped unless
//! `ANACONDA_GAME_DIR` is set; nothing about the game is stored here.

use anaconda_harness::{census, require_game};

#[test]
fn game_folder_has_files() {
    let dir = require_game!();
    let c = census(&dir).unwrap();
    assert!(c.files > 0, "{} holds no files", dir.display());
    eprintln!("game folder: {} files, {} bytes", c.files, c.bytes);
}
