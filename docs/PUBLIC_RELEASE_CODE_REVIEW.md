# Public Release Code Review

Date: March 5, 2026
Context: Review of the `feat_tensorrt-model-optimization` worktree before pushing the branch to GitHub and merging into `main`.

## Findings

1. High: the documented legacy entry points are broken, but they are still presented as first-class public interfaces. [BFS_cli.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/BFS_cli.py#L24) imports `load_params_csv` and `run_pipeline_headless` from `BFS`, while [BFS.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/BFS.py#L31) only contains a thin Streamlit shim and [BFS.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/BFS.py#L35) points `--legacy` to `BFS_legacy.py`, which is not in the repo. The README and docs still tell users to run these paths: [README.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/README.md#L462), [README.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/README.md#L491), [docs/cli.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/docs/cli.md#L10). Public users following the docs will hit import/runtime failures immediately.

2. High: a large chunk of the public documentation advertises APIs and modules that no longer exist. Examples: [README.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/README.md#L475) imports `bfs2.workflows`, [README.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/README.md#L506) uses `segment_nuclei_3d`, [README.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/README.md#L540) uses `run_full_analysis`, [docs/quickstart.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/docs/quickstart.md#L54) runs `bfs2.workflows.run_pipeline`, [docs/quickstart.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/docs/quickstart.md#L125) imports `bfs2.utils.io`, and [docs/quickstart.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/docs/quickstart.md#L171) imports `bfs2.segmentation.segment`. Those modules are absent from `bfs2/`, so the published docs are materially misleading.

3. Medium: the repo still contains obvious internal and cleanup artifacts that should not ship in a public-facing source tree. Tracked examples include [CLEANUP_MANIFEST.txt](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/CLEANUP_MANIFEST.txt), [CODE_REVIEW_ISSUES_AND_IMPLEMENTATION_PLAN.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/CODE_REVIEW_ISSUES_AND_IMPLEMENTATION_PLAN.md), [CLI_README.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/CLI_README.md), [benchmark_results_20260113_115756.txt](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/benchmark_results_20260113_115756.txt), [nd2-fsspec-pr](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/nd2-fsspec-pr), and [issue](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/issue). [pip_freeze_local_env.txt](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/pip_freeze_local_env.txt#L1) also leaks the local Windows username. None of this is source code users need; it makes the repo look uncurated.

4. Medium: several top-level files are dead exploratory scripts masquerading as product code or tests, with hardcoded personal or internal paths. [test_fsspec_standalone.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/test_fsspec_standalone.py#L8) hardcodes a local dev path, [test_fsspec_standalone.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/test_fsspec_standalone.py#L13) and [test_nd2_extraction.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/test_nd2_extraction.py#L17) hardcode internal network data, and the standalone readers [remote_nd2_reader_standalone.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/remote_nd2_reader_standalone.py#L1) and [nd2_fsspec_reader.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/nd2_fsspec_reader.py#L1) duplicate functionality already living in [bfs2/io/remote_file_utils.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/bfs2/io/remote_file_utils.py#L1). They are also outside the configured test discovery path [pytest.ini](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/pytest.ini#L5), so they are effectively unmaintained baggage.

5. Medium: part of the test suite is dead and gives a false sense of coverage. [tests/test_integration/test_streamlit_logic.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/tests/test_integration/test_streamlit_logic.py#L9) explicitly says it targets legacy `BFS.py`, and [tests/test_integration/test_streamlit_logic.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/tests/test_integration/test_streamlit_logic.py#L23) skips the entire file when those helpers are unavailable. Since `BFS.py` no longer exports them, those tests are inert while current parameter helpers live in [bfs2/ui/streamlit_app/params.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/bfs2/ui/streamlit_app/params.py#L2073).

6. Low: there are still obvious placeholder and public-polish issues. [docs/about.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/docs/about.md#L62) says `[License information]`, [docs/about.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/docs/about.md#L68) says `[Publication details]`, and [docs/about.md](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/docs/about.md#L76) links to `your-username/bfs2_refactor`. [bfs2/ui/streamlit_app/app.py](/mnt/c/dev/feat_tensorrt-model-optimization_codex/bfs/bfs2/ui/streamlit_app/app.py#L434) labels a GitHub repo link as "Documentation".

## Residual Risks

- I did not run the full test suite; this environment is missing some runtime dependencies, and the review was static and manual.
- `models/` contains two checked-out artifacts totaling about 1.2 GB in the worktree. If those are not intentionally part of the public release, remove or document them clearly.

## Recommended Cleanup Order

1. Remove or quarantine legacy wrappers and exploratory root files, then make docs point only to supported `bfs`, `bfs2-ui`, and `bfs2.api` surfaces.
2. Delete tracked non-source artifacts such as `issue/`, `nd2-fsspec-pr/`, benchmark outputs, freeze snapshots, and review notes, or move them to a non-public archive.
3. Replace skipped legacy tests with tests against the current modules in `bfs2/`.

## Notes For Merge Planning

- If you push this branch publicly before cleanup, the most visible problems will be broken setup instructions and stale API examples.
- If the branch must be merged to `main` first for workflow reasons, treat this file as a pre-cleanup checklist and avoid presenting the branch as public-ready until the high-severity items are addressed.
