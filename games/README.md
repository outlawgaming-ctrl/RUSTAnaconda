# Per-game files

This folder holds **only** short per-game files. Everything else here is
ignored by git (see `DATA-RULES.md`).

```
games/
  <sha256 of the main executable, lowercase hex>/
    hooks.toml
    tests/<name>/test.toml
```

No game titles, publisher names or character names appear anywhere: not in
the folder name, not in the files, not in comments.

## `hooks.toml`

Addresses with neutral role names, found by our own analysis. The format is
settled in step 2 of `docs/design.md`; until then the only key is:

```toml
# Executable hash, repeated so a renamed folder is caught.
sha256 = "<64 hex chars>"
```

## `tests/<name>/test.toml`

An input script, the frame numbers to capture and the tolerance per frame.
The expected frames themselves are game output and stay in the local work
folder (`ANACONDA_WORK`), never in git.
