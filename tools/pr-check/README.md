# pr-check

The `pr-check` workflow (`.github/workflows/pr-check.yml`) runs `pr_check.py`
on every pull request. It fails, with a list of problems, when the pull
request:

- adds a path that DATA-RULES.md keeps out of git (game files and packages,
  extracted assets, built binaries, captures, saves, logs, traces, generated
  Rust), or a `games/` path other than `games/<sha256>/hooks.toml`,
  `games/<sha256>/tests/<name>/test.toml` and `games/README.md`;
- adds or changes a file over 1 MB (sizes from the head commit's tree);
- adds or changes a file the API gives no diff for (binary or too large)
  that is not UTF-8 text, other than a `docs/` PNG image. A large text file
  under the size limit is read whole from the head commit, and every word in
  it is checked against the denied list below;
- has a body without text under each of the headings `Compiled`,
  `Unit tested`, `Run in game` and `Seen by a person`;
- has a word in its title, body, branch name, commit messages, changed paths
  or added lines whose SHA-256 (lowercased) is in `denied-word-hashes.txt`.

If the GitHub API fails or returns something unexpected, the check fails
closed (exit 2) rather than passing.

The workflow runs the checker from the base commit, so changes to this folder
take effect only after they are merged.

```sh
python3 -I tools/pr-check/test_pr_check.py   # unit tests, no network
```
