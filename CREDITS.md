# Credits and third-party notices

Licence texts are kept in [`third_party/licenses/`](third_party/licenses/).

## RustXenon

- Project: https://github.com/mobdon/RustXenon (the owner's own Xbox 360
  recompiler)
- Licence: MIT, Copyright (c) 2026 mobdon. Same text as this repository's
  [LICENSE](LICENSE).
- Use: the repository layout, data rules, coding rules, pull request check
  (`tools/pr-check`) and the frame comparison in `crates/compare/src/lib.rs`
  come from RustXenon and were adapted here.
- Measurement and build id (port plan A1 and A2, design.md §5 step 0), from
  RustXenon commit `22254b71d6471eba4754a25e27591f7b56eda59e`:
  `crates/host/build.rs` (build id) became `crates/host/build.rs`; the
  `.prev.log` log keeping in `crates/host/src/lib.rs` became
  `crates/host/src/log.rs`; `crates/window/src/pace.rs` became
  `crates/measure/src/pace.rs` (hitch limit made relative to the requested
  frame interval; its per-refresh counts and shortest interval left out
  until the window, port plan step C7, needs them); the counting allocator, `rust_heap` and `host_rss` in
  `crates/host/src/lib.rs` became `crates/measure/src/memory.rs`; and
  `utc_now` and `utc_text` in `crates/draw/src/lib.rs` became
  `crates/measure/src/utc.rs`.
- Regression runner: `crates/regress/src/{lib,main}.rs`,
  `crates/regress/src/bin/xenon-regress-fake.rs` and
  `crates/regress/tests/runner.rs`, plus the job object in
  `crates/play/src/job.rs`, at commit
  22254b71d6471eba4754a25e27591f7b56eda59e, adapted into `crates/regress`
  (`anaconda-regress`).
