# BFS2 Structural Audit and Remediation Plan

**Date:** 2026-08-07
**Commit audited:** `e7fe9f14` (branch `main`, clean tree)
**Graph source:** `graphify-out/graph.json`, built at `f278e898` — 27,159 nodes / 56,436 edges.
Only docs/chore commits separate `f278e898` from `e7fe9f14`, so the graph is code-current.
**Relationship to prior work:** supersedes the analysis prose behind PR #613. The *code* in
PR #613 is correct and should merge; the *prose* that motivated it contains three errors,
corrected in §3.

---

## 1. Method and limits

Every metric below was recomputed directly from `graphify-out/graph.json` and from a fresh
`ast` parse of `bfs2/`, rather than being read out of `GRAPH_REPORT.md`. Where this audit and
the earlier analysis disagree, the disagreement is called out explicitly in §3.

**What was executed.** The import-cycle results were produced by running Tarjan SCC over two
independently built graphs (one from the graphify edge list, one from a direct `ast` parse),
and cross-checked a third time by extracting the guard test from PR #613 and running it against
the current `main` working tree: **11/11 passed**. The working tree was restored afterward.

**What was not executed.** No GPU, Streamlit, or napari code was run. Findings F2 and F3 are
read-only source analysis — the divergence is demonstrable from the source, but the
user-visible symptom has not been reproduced on a machine with a partial cuML install.

**Deliberately out of scope.** Package restructuring, dependency inversion, or any
"de-tangling" work. The measurements in §2 do not support it. See §6.

---

## 2. Structural baseline (measured, not asserted)

| Metric | Measured | Reading |
|---|---|---|
| Density | 0.000153 | Extremely sparse |
| Median / p99 / max degree | 2 / 32 / 479 | Textbook scale-free |
| Degree-1 nodes | 45.1% | Normal leaf fraction |
| Modularity Q | 0.791 | Very strongly modular |
| Internal-edge share | 79.5% | Most edges stay inside their community |
| Communities / singletons | 965 / 12 | Healthy |
| Giant component | 87.0% (23,637 nodes) | One connected system |
| `bfs2.utils` instability | **I = 0.00** (Ce=0, Ca=17) | Stable core, confirmed |
| `bfs2.ui` instability | **I = 1.00** (Ce=13, Ca=0) | Unstable leaf, confirmed |

**Package layering is genuinely clean and needs no work.** The force-directed "hairball" is a
rendering artifact of drawing 27k nodes, not a property of the code.

### 2.1 Import cycles — settled

At **package** granularity there are 8 bidirectional pairs. Seven are broken in one direction
by a function-local import. One is not:

```text
io           -> preprocessing   bfs2/io/filelist_generator.py:33   (module level)
preprocessing -> io             bfs2/preprocessing/raw_extraction.py:21,22
                                bfs2/preprocessing/orchestrator.py:24   (module level)
```

At **file** granularity — including ancestor `__init__.py` edges and module-scope `try` blocks —
there are **zero** strongly-connected components across 152 modules / 219 edges. No module can
raise `ImportError` from a cycle. The package cycle is safe because `bfs2/preprocessing/crop.py`
imports nothing from `bfs2.io`; it is a leaf.

This is a layering smell, not a runtime hazard. It is already guarded (see §4, A1).

---

## 3. Corrections to the earlier analysis

Recorded so the errors are not re-derived from the stale prose.

**C1 — "Each cycle is broken in exactly one direction by a lazy import" is false.**
`io ↔ preprocessing` is module-level in *both* directions. The earlier prose missed it. The
*implementation* in PR #613 did not: its `test_bfs2_module_import_graph_is_acyclic` covers the
general invariant and the comment block above it names the pair explicitly. Trust the shipped
test, not the prose.

**C2 — "155 singleton communities" is wrong; the measured value is 12.** The docs island is
accurate: 1,611 disconnected `document` nodes, expected, not a defect.

**C3 — "`utils` Ca=399, Ce=0" is symbol-level fan-in, not package-level.** At package
granularity it is Ca=17, Ce=0. Same conclusion (I=0.00); label the unit so the number is
reproducible.

---

## 4. Findings and actions

Ranked by value. A-items are process; F-items are code.

### A1 — Merge PR #613, but not on the current review state

**Status:** open since 2026-08-07 04:15Z, branch `refactor/symbol-collisions-and-import-guards`,
2 commits, 29 commits behind `main`.

All checks green: Lint, Test (Linux), Test (Windows), Docs Build, codecov/patch, codecov/project.
Its guard test still passes against current `main` (verified, §1), so the branch has not gone stale.

**Blocker: the CodeRabbit review never ran.**

```text
gh api repos/derekthirstrup/BFS/issues/613/comments \
  --jq '.[0] | "created=\(.created_at) updated=\(.updated_at) ratelimited=\(.body|test("Review limit reached"))"'
# created=2026-08-07T04:16:03Z updated=2026-08-07T04:16:03Z ratelimited=true
```

`updated_at == created_at` means the summary comment was never overwritten with a walkthrough,
and there are **0** inline review comments — yet the `CodeRabbit` status context reads SUCCESS.
This is exactly the trap documented in `CLAUDE.md` under "Before Merging".

**Action.** Re-request with an `@coderabbitai review` comment, wait for a genuine walkthrough,
then merge. Do **not** rebase first: the branch is not conflicted and already passes against
`main`, and a force-push costs a full re-review against the same throttled quota.

**Merge it early, not late.** PR #613 makes 28 one-line `get_param()` edits in
`bfs2/ui/streamlit_app/pages/visualize.py`. PR #610 rewrites +224/-31 of the same file. Whichever
lands second pays the rebase, and for #613 a rebase also costs the fresh CodeRabbit review it is
already waiting on. #613 is the smaller change and is review-blocked rather than work-blocked, so
sequencing it first minimizes total cost.

### F2 — The UI advertises GPU capabilities the engine will not use

**Files:** `check_cuml_available` / `check_sklearn_available` / `check_gpu_ridge_available` in
`bfs2/ui/streamlit_app/pages/classification.py`, versus `HAS_CUML` / `HAS_SKLEARN` in
`bfs2/classification/classifier.py` and `HAS_GPU_RIDGE` in `bfs2/classification/classifier_trainer.py`.

The Streamlit page reimplements three capability checks that already exist in the engine, and
the implementations genuinely disagree:

| Check | Engine | UI page |
|---|---|---|
| `check_cuml_available` | `HAS_CUML` — requires `cupy` **and** `cuml.ensemble.RandomForestClassifier` **and** `cuml.preprocessing.LabelEncoder` (`classifier.py`, `HAS_CUML` import guard) | bare `import cuml` |
| `check_sklearn_available` | `HAS_SKLEARN` — requires `sklearn.ensemble.RandomForestClassifier` **and** `sklearn.preprocessing.LabelEncoder` (`classifier.py`, `HAS_SKLEARN` import guard) | bare `import sklearn` |
| `check_gpu_ridge_available` | `HAS_SKLEARN and HAS_CUPY and SKLEARN_VERSION >= (1,8)` (`classifier_trainer.py`, `HAS_GPU_RIDGE`) | re-derives the version test locally |

With `cuml` installed but `cupy` missing, or with either submodule broken, the UI offers GPU
classification while the engine silently falls back to sklearn. The engine flags are computed
once at import; the UI versions re-import on every call.

**Action.** Delete the three functions from `pages/classification.py` and import the engine's.
`bfs2/ui/streamlit_app/model_discovery.py` already demonstrates the right pattern — a thin
re-export delegating to `bfs2.classification.model_paths` — so follow it.

**Tests.** Add unit tests asserting the UI-facing check returns the engine flag, with the
engine's `HAS_CUML` / `HAS_SKLEARN` / `HAS_GPU_RIDGE` monkeypatched both ways. Per `CLAUDE.md`,
guard nothing behind a real `cuml` import — CI has neither cuML nor CuPy.

### F3 — Two UI pages carry drifted copies of the same helpers

**Files:** `bfs2/ui/streamlit_app/pages/classification.py` and
`bfs2/ui/streamlit_app/pages/visualize.py`.

Six top-level helpers are defined in both. Three are byte-identical; three have drifted:

| Helper | classification.py | visualize.py | Drift |
|---|---|---|---|
| `load_classes_from_annotation_file` | `:261` (12L) | `:111` (25L) | **Behavioral** — `visualize.py` reads CSV annotations, `classification.py` handles JSON only |
| `scan_image_directories` | `:355` (53L) | `:461` (92L) | Divergent |
| `scan_mask_directories` | `:287` (65L) | `:385` (73L) | Divergent |
| `generate_shortcuts` | `:229` | `:79` | Identical |
| `get_default_mitotic_classes` | `:480` | `:138` | Identical |
| `_has_zarr_children` | `:275` | `:373` | Identical |

The `load_classes_from_annotation_file` drift is user-visible: a CSV-annotated project shows its
class names on the Visualize page and not on the Classification page.

**Action.** Move all six into one shared module under `bfs2/ui/streamlit_app/`, taking
`visualize.py`'s stricter version where they differ, and import from both pages. Note
`scan_mask_directories` has a *third* definition in `bfs2/utils/folder_naming.py` — check
whether that is already the intended canonical home before creating a new module.

**Tests.** Extract the scanning logic as pure functions over a `tmp_path` tree so it is testable
without Streamlit, per the `CLAUDE.md` coverage rule.

### F4 — Thirteen modules are never referenced by any test

4,216 lines (2% of `bfs2/`). Largest:

```text
929L  bfs2/classification/napari_widgets.py
535L  bfs2/segmentation/megaseg_prediction.py
458L  bfs2/postprocessing/nvcomp_codec.py
422L  bfs2/tracking/batch_tracking.py
362L  bfs2/features/cp_measure_gpu/measureobjectintensitydistribution.py
310L  bfs2/tracking/interval_optimization.py
237L  bfs2/utils/qt_dock.py
210L  bfs2/utils/debug_utils.py
172L  bfs2/training/eval_worker.py
166L  bfs2/tracking/outlier_splitter.py
161L  bfs2/utils/batch_logger.py
153L  bfs2/config/default_configs.py
101L  bfs2/plugins/output_layout.py
```

Detection is by name reference across `tests/`, so this is a lower bound on coverage, not a
statement that each module is untested by any path.

**Already in flight.** PR #618 adds `tests/test_tracking/test_outlier_splitter.py` (+332, new
file) alongside a rewrite of `bfs2/tracking/outlier_splitter.py`. PR #619 touches
`measureobjectintensitydistribution.py`. Strike both from the list when those merge.

**Action.** Not a batch task. Triage in two passes: several of these are GPU- or Qt-bound
(`nvcomp_codec`, `qt_dock`, `napari_widgets`) and need mocked-backend tests rather than real
ones. Of what remains, `bfs2/config/default_configs.py` (153L), `bfs2/plugins/output_layout.py`
(101L), `bfs2/utils/batch_logger.py` (161L) and `bfs2/tracking/interval_optimization.py` (310L)
are the cheap ones — all four are pure logic with no CuPy, torch, Qt, napari or Streamlit import.

---

## 5. The open architectural question: file size, not package layering

`bfs2/` is 267 files / 213,946 lines, median file 429L. But:

- **18 files over 3,000 lines are 38% of the codebase.**
- 35 files over 1,500 lines are 53%.

```text
7,586L  192 fn   1 cls   bfs2/ui/dashboard/app.py
6,567L   75 fn   0 cls   bfs2/ui/streamlit_app/pages/load_data.py
6,261L  105 fn   4 cls   bfs2/cli.py
5,817L   74 fn   2 cls   bfs2/segmentation/orchestrator.py
5,245L   82 fn   1 cls   bfs2/plugins/plugin_spheroid_fluidization.py
4,937L   98 fn   5 cls   bfs2/plugins/plugin_spheroid_thickness.py
4,927L   50 fn   0 cls   bfs2/preprocessing/orchestrator.py
4,316L   81 fn   2 cls   bfs2/postprocessing/omezarr_converter.py
4,280L   61 fn   3 cls   bfs2/preprocessing/z_attenuation.py
3,936L   56 fn   0 cls   bfs2/ui/streamlit_app/pages/visualize.py
```

**Methodological caveat, and the reason this is easy to miss.** Modularity Q is computed on a
graph whose `contains` edges bind each function to its enclosing file. A 7,586-line file holding
192 functions therefore reads as one dense, tightly-knit community — it *raises* Q. The metric
that reports "well-layered" is partly rewarding the god-files.

Both statements are true simultaneously: package layering is clean (§2), and intra-file
organization is not. Do not let Q = 0.791 retire the second question.

**Action.** No refactor is proposed here — splitting a 6,000-line orchestrator is a project, not
a cleanup, and doing it speculatively contradicts the "no over-engineering" rule in `CLAUDE.md`.
The recommendation is narrower: treat these 18 files as the place where *new* code should not
land by default, and split opportunistically when a change already requires touching one.
If a future graphify pass is run, point it at intra-file structure in these 18 files; the
package-cycle question is now answered and guarded.

---

## 6. Checked and cleared — do not re-chase

Recorded so these are not re-opened by the next audit.

**`bfs2/tools/batch_norm.py` does not duplicate the denoise recast math.** It appears to define
seven functions that also live in `bfs2/preprocessing/denoise_contrast.py` — including the
`raw_max` / `out_min` / `out_max` recast. It is **not** a defect. `batch_norm.py:934-949` imports
the canonical implementations and **rebinds them over** the module-level fallbacks whenever
`bfs2` is importable, which is every real environment. The local copies exist only for running
the script by path without the package installed. Diffed at `e7fe9f14`: the sole differences are
function-local `import numpy as np` statements and one docstring word. The pattern works as
designed and is documented in place.

**`bfs2/preprocessing/denoise_cp3_runner.py`'s copies of `get_array_module_from_array`,
`xp_percentile`, and `xp_clip` are deliberate.** It imports no `bfs2` modules at top level
because it runs in the separate `bfs2-cp3` conda environment.

**The `api.py` facade duplicates (`run_segmentation`, `run_tracking`, `run_training`,
`load_params_csv`, `run_labelfree_selection`) are intended.** They are the public entry-point
layer over the orchestrators, not accidental copies.

**The docs island (1,611 disconnected `document` nodes) is expected**, not a defect.

---

## 7. Staleness: what to re-verify, and when

There were **28 open PRs (~15,000 lines)** when this was written. The obvious move is to hold the
plan until the queue drains and re-run graphify against a settled `main`. That is the wrong call,
for two reasons: the queue includes PRs open since #120 that may never merge, so "wait for all"
has no completion date; and the findings do not share a shelf life. They split cleanly.

**Durable — do not re-run graphify for these.** §2 (baseline), §3 (corrections), §5 (file size),
§6 (cleared). Fifteen thousand lines against a 214,000-line codebase cannot move density,
modularity, or instability enough to change a conclusion. The `io ↔ preprocessing` cycle is a
structural fact that changes only if someone deliberately moves an import — and PR #613's guard
would fail loudly if they did.

**Volatile — re-verify against `main` before implementing.** Four open PRs land on the exact
files F2 and F3 rest on:

| PR | File | Size | Affects |
|---|---|---|---|
| #617 | `bfs2/classification/classifier.py` | +53/-3 | **F2** — defines `HAS_CUML` / `HAS_SKLEARN` |
| #610 | `bfs2/ui/streamlit_app/pages/visualize.py` | +224/-31 | **F3** — plus a new 516-line test file |
| #608 | `pages/classification.py`, `pages/visualize.py`, `classifier_trainer.py` | +2/-2, +5/-2, +2/-1 | Cosmetic; a mypy/pytest sweep across 72 files. Ignore. |
| #613 | `classifier_trainer.py`, `visualize.py` | see A1 | Merge first |

**F4 is already partly stale** — PR #618 adds the `outlier_splitter` test this plan originally
recommended prioritizing. That is the concrete evidence for the split: the aggregate findings held
while the file-specific one decayed within a day.

**Recommended sequence.**

1. Merge **#613** (A1) — blocked only on a genuine CodeRabbit review, and it gets more expensive
   the longer it waits behind #610.
2. Let **#617** and **#610** land. Re-read F2 and F3 against `main` at that point; the
   *conclusions* will likely survive but the `file:line` anchors will not.
3. Implement F2 and F3 then.
4. Re-run `graphify update .` once, after that batch. Its value is confirming the duplicate-symbol
   pairs disappeared — not re-deriving §2, which will not have moved.

Do not block §2/§3/§5/§6 on any of this. They are reportable now.

## 8. Verification

```bash
# A1 — confirm the guard still holds before merging PR #613
pytest tests/test_architecture/ -m unit -q

# F2/F3 — after the UI consolidation
pytest tests/test_classification/ tests/test_ui -m "not slow and not gpu" -q
# Non-mutating: --fix would rewrite the tree between the lint and the type
# check, so what mypy sees is not what you asked ruff about. Autofix as a
# separate, deliberate step.
ruff check bfs2/ tests/ && mypy bfs2/

# UI changes require runtime verification, per CLAUDE.md
/verify-app
```

Re-check the structure after the changes land. The post-commit hook rebuilds the graph in
roughly 37s; the expected delta is that F2/F3 remove duplicate-symbol pairs while the
cycle results in §2.1 stay unchanged.

```bash
graphify query "what depends on check_cuml_available"
```
