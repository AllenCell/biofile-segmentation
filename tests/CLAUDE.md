# Testing lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## The local env is NOT the CI env — pin-skew bugs pass here and red CI (CRITICAL)
`install/requirements/requirements-ci.txt` pins **`pandas==3.0.5`** while `pyproject.toml` allows
`pandas>=2.2,<4`, so a conda env sitting on 2.3.x runs different pandas than every CI job. A guard
added in #742 passed locally and failed **both** Test (Linux) and Test (Windows):
```python
sorted(series.astype(str).unique())   # scene ids, one of them missing
# pandas 2.3.3 -> ['S0', 'None']  both str, sorts fine
# pandas 3.0.5 -> ['S0', nan]     str + float -> TypeError: '<' not supported
```
`astype(str)` **no longer stringifies NA in pandas 3** — it leaves a float `nan` in the array. Use
`sorted(str(v) for v in series.unique())`, or `nunique(dropna=False)` when you are counting.
- **Before claiming a change is green, run the touched tests against a second dependency set.** The
  2.33.0 Windows install that carried the CI-era pins (`C:\dev\BFS2_<version>_3.13\BFS\.venv`) was
  on the decommissioned Threadripper and does not exist on the 5090 workstation; build the CI env
  itself instead (next bullet).
- **For a large PR, build the CI env itself and also run natively on Windows before pushing.** Use a
  venv from `install/requirements/requirements-ci.txt` plus `pip install -e . --no-deps`. It has no torch, and it pins
  Streamlit 1.65 and pandas 3. #815 and #817 passed the full local suite (15,725 tests) and still went red in CI
  six ways, and none of them showed up in the conda env:
  - A page that imported torch unguarded crashed in a torch-free env.
  - `AppTest.query_params` returns a one-item list in Streamlit 1.64 and a bare `str` in 1.65.
  - A test hard-coded `/` in a path.
  - A test fixture had CRLF line endings.
  - A test had a timing race.
  - Concurrent appends lost data on Windows. Windows has no atomic `O_APPEND`: `open(..., "ab")`
    seeks to the end and then writes, so concurrent appenders overwrite each other. Use `CreateFileW`
    with `FILE_APPEND_DATA` and without `FILE_WRITE_DATA` (`bfs2/ui/assistant/notes.py`).

  Each of these cost a CI round trip that a CI-like run would have caught in minutes.
- **Windows filename rules bite test fixtures, not just production paths.** A fixture directory named
  `Python -> Install` (exercising a POSIX path containing `" -> "`) is unrepresentable on Windows:
  `>` is reserved, and `mkdir` fails with `OSError: [WinError 123] The filename, directory name, or
  volume label syntax is incorrect`. Mark such a case `@pytest.mark.skipif(sys.platform == "win32")`
  rather than reshaping the scenario.

## A regression test that passes on the pre-fix tree is not a test — run it there first
Non-negotiable for every new test in a fix PR: **check out the pre-fix code and watch the test fail.**
The #742 review round shipped one that could never fail. It asserted that a genuine `predict_proba`
error propagates instead of being swallowed, using a `random_forest` fixture — but
`RandomForestClassifier.predict()` is implemented as `proba = self.predict_proba(X)`, so the injected
failure raised inside `predict()`, one line *above* the branch under test, on both the fixed and the
broken tree. Switching the fixture to `logistic_regression` (whose `predict` goes through
`decision_function`) made it a real guard.
- **Check what the fixture's own implementation calls** before stubbing a method on it.
- **Use a pre-fix worktree** (`git worktree add <scratch> <base>`) whenever the module imports local
  siblings: `git show <base>:<module> > /tmp/before.py` loads that one file, but its `from bfs2...`
  imports still resolve to the *current* tree, so you end up testing pre-fix code against post-fix
  dependencies and can get a false pass. The single-file copy is only safe for a self-contained
  module whose local dependencies are unchanged.

## Codecov Patch Gate vs CI-Absent Deps — extract the loop, don't pragma
CI installs no imageio/cellpose/cupy, so a function that early-returns without them has an *uncovered body* — and any line you MODIFY inside it becomes an uncovered patch line even though the function was never covered (PR #693, `export_track_overlay`). Moving an import into a branch (`from cellpose import transforms`) also turns the import into a patch line. Fix pattern: extract the loop into a helper testable without the dep (`_build_track_overlay_frames`) and cover import/call lines by faking the module in `sys.modules` via monkeypatch. Check `install/requirements/requirements-ci.txt` for the dep BEFORE writing an e2e test that would skip in CI.

## Test Coverage (CI Requirement)
- **All new functions MUST have tests** — Codecov CI will fail if coverage drops
- New UI helper functions, utility functions, and any non-trivial logic need unit tests
- Use `@pytest.mark.unit` for fast tests, `@pytest.mark.gui` for widget tests
- If a function is too tightly coupled to Streamlit to test, extract the logic into a testable pure function
- **Tests that import a heavy/optional dep MUST `pytest.importorskip("<dep>")`** — the CI Test job installs the lightweight `install/requirements/requirements-ci.txt` then `uv pip install -e . --no-deps`, so pyproject-only deps (e.g. `geff`, and anything excluded from `requirements-ci.txt` like torch/cupy/napari) are **absent in CI**. A test that does real work with such a dep (not just monkeypatching its import) passes locally but reds Test (Linux) + Test (Windows). Guard the dep-requiring path with `pytest.importorskip("geff")` at the top of that test, like `tests/test_tracking/test_geff_export.py::test_write_geff_roundtrips`. Tests that only exercise the *failure* path (missing input, monkeypatched ImportError) don't need the guard — they never reach the import. First hit: PR #490 (geff export-failure tests).
