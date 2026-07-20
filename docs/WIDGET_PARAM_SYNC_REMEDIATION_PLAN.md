# Widget ↔ Param-Sync Remediation Plan (executable)

**Audience:** an automated Claude Code CLI agent (model `Fable`) running in **dynamic workflow mode**.
**Target branch for fixes:** `main` (delivered via per-task PRs from the existing branch `fix/code-review-main-remediation`).
**This doc lives on:** `fix/code-review-main-remediation`.
**Worked reference fix (UNMERGED):** branch `fix/denoise-zstd-compression` (off `main`). **Not on `main`** — the zstd bug is still open on `main` (see §3).
**Companion results file:** `docs/WIDGET_PARAM_SYNC_VALIDATION_RESULTS.md` (same Task IDs).

> **Line numbers verified against fresh authoritative main.** Every source location in this plan was re-verified against the **fresh authoritative `main`** checkout at `C:\dev\BFS2_main_source\BFS` (branch `main`, HEAD `633e96f6`, `== origin/main`) using `git -C "C:\dev\BFS2_main_source\BFS" --no-pager grep -n <symbol> -- <path>`. An earlier revision of this plan used line numbers from a **stale** checkout; those have been reconciled to fresh-main values throughout (per-task citations and the verification appendix). Fixes target `main` via the existing branch/PR.
>
> **mkdocs safety.** Do not use markdown links to source `.py` files (mkdocs `--strict` will choke on relative links to non-doc files). Always cite source as an inline code span, e.g. `bfs2/config/_default_params.py:158`.

---

## 1. Overview — why this matters

The per-project **`processing parameter.csv`** (referred to here as "the params CSV") is the **single source of truth** that validates correctness for a run. The Streamlit GUI is only an editor for that CSV; the headless CLI and every stage runner read the CSV (never the live widgets). Therefore the correctness contract is:

> **Every GUI widget's state must be faithfully persisted to the params CSV, and faithfully forwarded from the CSV to the runners/subprocesses.**

We recently fixed one instance of this contract being violated — the **`denoise_compression` ("zstd") bug**: the TIFF-compression dropdown's value was silently dropped, so denoised TIFFs were written **uncompressed**. Root cause: the key was never registered in `DEFAULT_PARAMS`, so the page seeder fed it `""`, the full-save dropped it, and the orchestrator's `params.get(...)` returned a falsy value that fell through to "no compression".

A full audit found the **same bug class recurs across ~40+ widgets and whole feature tabs**. This document catalogs every impacted widget, the exact buggy source line **on `main`**, and the target fix, so the executing agent can implement and validate each one independently.

### 1.1 The five failure modes (the plan's vocabulary)

| Mode | Name | Definition |
|------|------|------------|
| **A** | **missing-from-defaults** | Key is not a row in `DEFAULT_PARAMS` (`bfs2/config/_default_params.py`). Consequence: never hydrated by the global CSV→widget sync, seeded `""` by the page seeder, and **silently dropped** by the full save (`save_params_csv_simple`). |
| **B** | **key-mismatch** | UI/collector writes one key name; the runner/CLI/sync reads a *different* name. The value is persisted but never reaches (or is never read by) the consumer. |
| **C** | **empty-bypasses-default** | Consumer uses `params.get(key, default)` (or `str(params.get(key, "true"))`). A present-but-empty `""` value is returned as-is, bypassing the intended default — for bools, `""` is falsy and silently disables a default-on feature. |
| **D** | **type/label-coercion** | UI persists a human-readable display label (e.g. `"v2 (napari compatible)"`, `"Blosc Zstd (default)"`, capitalized `"Percentile"`) that the headless CLI/runner parses raw, causing parse failure or wrong branch selection. |
| **E** | **sticky-override** | `_collect_from_session` prefers the stale params-dict value over the just-changed live widget when they differ, so an edit can be silently reverted on collect. |
| **F** | **not-forwarded** | Value is persisted correctly but **no runner ever reads it** — the feature/tab is inert (dead production path). |

### 1.2 The safe vs unsafe read idioms

- **SAFE read:** `get_param(params, key, default)` — returns `default` if the key is missing **or** the value is `""`. Verified on `main` at `bfs2/config/params_io.py:286`.
- **UNSAFE read (mode C):** plain `params.get(key, default)` — returns `""` for a present-but-empty key, bypassing `default`.

---

## 2. Central machinery reference (the sync pipeline)

The executor must understand this data flow before changing anything. All lines verified against `main`.

| Role | Location (`main`) | Behavior / why it matters |
|------|-------------------|---------------------------|
| Authoritative registry | `bfs2/config/_default_params.py` (`DEFAULT_PARAMS`) | Every known key + default value + stage. **A key absent here is invisible to hydrate and save.** |
| Global CSV→widget sync | `bfs2/ui/streamlit_app/state.py:343` (`sync_widget_state_from_params`), loop `state.py:461`, complete log `state.py:499` | Iterates **only** over `DEFAULT_PARAMS`. Any key absent there is never hydrated globally (mode A). |
| Page seeder (preproc) | `bfs2/ui/streamlit_app/pages/preprocessing.py:161` (`_typed_param_default`), `:162` returns `_PARAM_DEFAULTS.get(param_name, "")`, used at `:235` | Returns `""` for unregistered keys — the exact zstd seeding bug. |
| Persistence | `bfs2/ui/streamlit_app/widget_collectors.py` collectors → `batch_update_params` (`bfs2/ui/streamlit_app/params.py:189`) | bool→`"true"`/`"false"`, list→comma-join. |
| Sticky reconcile | `bfs2/ui/streamlit_app/widget_collectors.py:61` (`_collect_from_session`), reconcile block ~`:84`-`:100` | Prefers params-dict value over live widget when they differ (mode E trap: `if params_val != ss_str: value = params_val`). |
| Full save | `bfs2/ui/streamlit_app/params.py:260` (`save_params_csv_simple`, body `:275`-`:303`), DEFAULT_PARAMS loop `:277`, plugin preserve `:288`-`:292` | Writes only `DEFAULT_PARAMS` rows **plus** `plugin_*` rows; **unregistered keys are silently dropped on Save** (mode A). |
| Safe read | `bfs2/config/params_io.py:286` (`get_param`) | Returns `default` if key missing **or** value `""` (SAFE). |
| Migration / heal | `bfs2/config/params_io.py:146` (`migrate_params_csv`) | Where empty/invalid legacy values are healed and dtype-cast (see reference fix). |
| Unsafe read (mode C) | scattered `params.get(k, default)` | Returns `""` for present-but-empty key, bypassing default. |
| UI→runner bridge | `bfs2/ui/streamlit_app/actions/pipeline_actions.py`, `bfs2/api.py`, each stage `orchestrator.py` | Where CSV values become runner/request fields; mode B/F bugs live here. |

---

## 3. The canonical fix template (the 4-part zstd pattern)

> **The zstd bug is STILL OPEN on `main`.** Fresh-main verification: `bfs2/preprocessing/denoise_parallel.py:977` still reads the **old buggy** `compression = str(params.get("denoise_compression", "zstd"))`, and `denoise_compression` is **absent** from `DEFAULT_PARAMS` on `main`. The hardened read + registry row + migration heal exist **only on the unmerged branch `fix/denoise-zstd-compression`**, which is the worked example below. Treat the zstd fix as a real, not-yet-merged main bug — it should land on `main` via the same PR flow as the rest of this plan (or by merging that branch).

Every mode-A and many mode-C fixes follow the **4-part pattern** demonstrated on the unmerged branch `fix/denoise-zstd-compression` (worked example — read its diff before starting). Line numbers below are from that **branch**, not `main`:

1. **Register in `DEFAULT_PARAMS`.** Add a row in `bfs2/config/_default_params.py` with the canonical default + correct `Stage`. The reference branch added `denoise_compression` at `bfs2/config/_default_params.py:576` (on that branch; the row does not exist on `main`):

```python
{"Parameter": "denoise_compression", "Value": "zstd", "Stage": "denoise", "Description": "TIFF compression codec for denoised output"},
```

2. **Heal legacy CSVs in `migrate_params_csv`.** For CSVs written before the key existed (empty/invalid value), coerce to a valid default + cast object dtype. Reference fix at `bfs2/config/params_io.py:201`-`209`:

```python
elif param_name == "denoise_compression":
    # denoise_compression was historically missing from DEFAULT_PARAMS,
    # so old CSVs may carry an empty/invalid value.
    if current_val not in ("zstd", "zlib", "none"):
        current_val = "zstd"
```

3. **Empty-safe read in the runner.** Treat empty/missing as unset → canonical default. On `main` the read is still the buggy `bfs2/preprocessing/denoise_parallel.py:977` `compression = str(params.get("denoise_compression", "zstd"))`; the reference branch hardens it to:

```python
compression = str(params.get("denoise_compression") or "zstd").strip() or "zstd"
```

   (Equivalently, switch the consumer to `get_param(params, key, default)`.)

4. **Regression test.** Add a round-trip / heal test mirroring `tests/test_config/test_params_io.py` style.

**When each part applies:**
- **Mode A** → parts 1, 2 (if legacy CSVs exist in the wild), 4. Part 3 only if the consumer is also mode C.
- **Mode C** → part 3 (empty-safe read) + part 4. Part 1 only if the key is also unregistered.
- **Mode B** → rename one side so UI/collector/runner agree on a single key, + register if needed (part 1) + part 4.
- **Mode D** → persist the **canonical** value (UI maps label→canonical *before* `set_param`), + migrate existing label values (part 2) + part 4.
- **Mode E** → narrow `_collect_from_session` so a fresh widget edit wins; + part 4.
- **Mode F** → wire the persisted key into the runner (or, if intentionally dead, remove the UI and the orphan rows); + part 4.

---

## 4. Phased task list

**Phase 1 = HIGH** (systemic root causes S1/S2 + defects H1–H22).
**Phase 2 = MEDIUM.**
**Phase 3 = LOW / cleanup.**

Each task block is self-contained, independently actionable, and idempotent (re-running yields no further change). Record results in the companion file under the same Task ID.

> **Failure-mode legend** reused throughout: A=missing-from-defaults, B=key-mismatch, C=empty-bypasses-default, D=type/label-coercion, E=sticky-override, F=not-forwarded.

### 4.0 Systemic root causes (fix the machinery first)

These shape how the per-defect tasks are validated; address the cross-cutting guards before/with Phase 1.

- **S1 (mode A, HIGH):** ~40 widget keys are not in `DEFAULT_PARAMS` → not hydrated, seeded `""`, dropped on full Save. Fixed incrementally by the per-key Phase-1 tasks (each adds its registry row). **Acceptance for S1 overall:** after Phase 1, a test asserts every UI widget key that is meant to persist has a `DEFAULT_PARAMS` row (or is an allowed `plugin_*`/derived key).
- **S2 (mode C, HIGH):** empty-bypasses-default for bools — `bfs2/preprocessing/denoise_parallel.py:980` (`denoise_cudnn_benchmark`) and `:1067` (`denoise_force_device_sharding`) use `str(params.get(k, "true")).lower() in (...)`, so `""` is falsy and silently disables a default-on feature. Fixed by **WPS-H1**.
- **S3 (mode E, MED, systemic):** `bfs2/ui/streamlit_app/widget_collectors.py:61` `_collect_from_session` lets a stale params-dict value win over a just-changed widget (reconcile block ~`:84`-`:100`). Fixed by **WPS-M-S3**.
- **S4 (mode D, HIGH for headless):** display labels persisted into CSV (e.g. `"v2 (napari compatible)"`, `"Blosc Zstd (default)"`) that the CLI parses raw. Fixed by **WPS-H14** (+ migration).
- **S5 (mode F, HIGH):** whole feature areas save params no runner reads. Fixed by **WPS-H4/H5/H7/H8/H15/H17** as applicable.

---

### Phase 1 — HIGH severity (H1–H22)

#### WPS-H1 — `denoise_cudnn_benchmark`, `denoise_force_device_sharding` (S2)
- **Param keys:** `denoise_cudnn_benchmark`, `denoise_force_device_sharding`
- **Stage / mode:** Preproc / **A + C**
- **Buggy location (`main`):**
  - `bfs2/preprocessing/denoise_parallel.py:980` — `cudnn_benchmark = str(params.get("denoise_cudnn_benchmark", "true")).lower() in ("true", "1", "yes")`
  - `bfs2/preprocessing/denoise_parallel.py:1067` — `force_device_sharding = str(params.get("denoise_force_device_sharding", "true")).lower() in ("true", "1", "yes")`
  - Both keys **absent** from `bfs2/config/_default_params.py` (verified).
  - *(Audited branch cited `:983`/`:1070`; `main` is `:980`/`:1067`.)*
- **Why it's wrong:** present-but-empty `""` → falsy → cuDNN benchmark / device sharding silently **OFF** despite UI default `True`.
- **Target fix:** apply empty-safe read `str(params.get(k) or "true").lower() in (...)` at both lines **AND** register both keys in `DEFAULT_PARAMS` (Stage `denoise`, Value `true`). Add `migrate_params_csv` heal for empty/invalid → `true`.
- **Acceptance:** with CSV value `""` or missing, both flags resolve `True`; with `"false"` they resolve `False`; both keys present in `DEFAULT_PARAMS`; round-trip test passes.

#### WPS-H2 — denoise advanced keys + `zatt_input_source` (mode A)
- **Param keys:** `denoise_save_queue_depth`, `denoise_max_inflight`, `denoise_use_bfloat16`, `denoise_compile_model`, `denoise_use_tensorrt`, `denoise_trt_cache_dir`, `zatt_input_source`
- **Stage / mode:** Preproc / **A**
- **Buggy location (`main`):**
  - Widgets in `bfs2/ui/streamlit_app/pages/preprocessing.py` (advanced denoise expander; widget lines not individually re-pinned on fresh main).
  - Reads in `bfs2/preprocessing/denoise_parallel.py`: `denoise_max_inflight` `:978`, `denoise_save_queue_depth` `:979`, `denoise_use_bfloat16` `:981`, `denoise_compile_model` `:982`, `denoise_use_tensorrt` `:983`, `denoise_trt_cache_dir` `:987`.
  - `zatt_input_source` read in `bfs2/preprocessing/orchestrator.py:1548`, `:2576`, `:3369`.
  - All seven keys **absent** from `bfs2/config/_default_params.py` (verified on fresh main).
- **Why it's wrong:** not hydrated, seeded `""`, dropped by `save_params_csv_simple` (mode A).
- **Target fix:** add all seven to `DEFAULT_PARAMS`, mirroring defaults/types in `bfs2/config/parameter_schema.py` (e.g. `denoise_save_queue_depth: int = 0` at `parameter_schema.py:106`, `denoise_use_tensorrt: bool = False` at `:123`). Stages: `denoise` for `denoise_*`, `denoise`/`zattenuation` for `zatt_input_source` (match existing zatt rows). Add migration default rows.
- **Acceptance:** each key round-trips GUI→CSV→reload→runner; present in `DEFAULT_PARAMS` with default matching `parameter_schema.py`; round-trip test passes.

#### WPS-H3 — `seg_fix_fragments_before/after`, `seg_fragment_max_pct`, `seg_load_from_seg_crops` (mode A)
- **Param keys:** `seg_fix_fragments_before`, `seg_fix_fragments_after`, `seg_fragment_max_pct`, `seg_load_from_seg_crops`
- **Stage / mode:** Segment / **A**
- **Buggy location (`main`):**
  - Widgets in `bfs2/ui/streamlit_app/pages/segment.py`: `seg_load_from_seg_crops` `:840`/`:849`, `seg_fix_fragments_before` `:934`, `seg_fix_fragments_after` `:945`, `seg_fragment_max_pct` `:956`; page `get_param` reads `:2943`-`:2947`.
  - Reads in `bfs2/segmentation/orchestrator.py`: `seg_load_from_seg_crops` `:2031`, `seg_fix_fragments_before` `:2077`, `seg_fix_fragments_after` `:2078`, `seg_fragment_max_pct` `:2079`.
  - All four **absent** from `bfs2/config/_default_params.py` (verified on fresh main).
- **Why it's wrong:** seeded `""`, dropped on Save; not globally hydrated (mode A).
- **Target fix:** register all four in `DEFAULT_PARAMS` (Stage `segment`; bools default `false`, `seg_fragment_max_pct` default `10`). Add migration default rows.
- **Acceptance:** each round-trips GUI→CSV→reload→`get_param`→orchestrator; present in `DEFAULT_PARAMS`; round-trip test passes.

#### WPS-H4 — `seg_cell_method` + cell-preprocessing prefixes `seg_cell_stitch_*` / `seg_cell_flow_*` (mode F/B)
- **Param keys:** `seg_cell_method`, `seg_cell_stitch_*`, `seg_cell_flow_*`
- **Stage / mode:** Segment / **F + B**
- **Buggy location (`main`):**
  - Widgets in `bfs2/ui/streamlit_app/pages/segment.py:721`, `:1253`, `:2591` (`seg_cell_method`); cell-preproc widgets in the same page.
  - `seg_cell_method` **is** registered (`bfs2/config/_default_params.py:1145`) — this is **mode F/B (not missing-from-registry)**.
  - The cyto path in `bfs2/segmentation/orchestrator.py` uses only `seg_method` and the `seg_stitch_*`/`seg_flow_*` prefixes; there is **no** read of `seg_cell_method` or `seg_cell_stitch_*`/`seg_cell_flow_*` in the run path.
- **Why it's wrong:** cell method + cell-preprocessing have no effect; cyto silently reuses the nuclei prefixes.
- **Target fix:** teach the orchestrator to select the cell prefix from `seg_cell_method` (read `seg_cell_stitch_*`/`seg_cell_flow_*` for the cyto channel). Register any `seg_cell_*` preprocessing keys still missing from `DEFAULT_PARAMS`.
- **Acceptance:** setting `seg_cell_method` ≠ `seg_method` changes cyto behavior; cell-preproc keys reach the cyto path; round-trip + a unit test asserting prefix selection.

#### WPS-H5 — `seg_multi_roi_enable`, `seg_multi_roi_max_components` (multi-ROI block) (mode F)
- **Param keys:** `seg_multi_roi_enable`, `seg_multi_roi_max_components`
- **Stage / mode:** Segment / **F**
- **Buggy location (`main`):**
  - Widgets `bfs2/ui/streamlit_app/pages/segment.py:1200`, `:1205`.
  - Both **registered** (`bfs2/config/_default_params.py:1395`, `:1401`) — this is **mode F (not missing-from-registry)**.
  - The orchestrator run path only calls `detect_roi_smart` (`bfs2/segmentation/orchestrator.py:2716`, import `:50`); it **never** calls a multi-ROI detector. (Note: `segment.py:2900`-`2901` passes `multi_roi`/`max_rois` into a page-side preview only.)
- **Why it's wrong:** the entire Multi-ROI UI is inert (mode F).
- **Target fix:** wire `detect_multi_roi_*` into the run path when `seg_multi_roi_enable` is true, **or** remove the UI block + registry rows if intentionally unsupported. Prefer wiring.
- **Acceptance:** enabling multi-ROI changes ROI detection in a run; if removed instead, no orphan keys remain. Round-trip test for the kept keys.

#### WPS-H6 — `seg_gpu_devices_select` (derived multiselect persisted) (mode A/B)
- **Param keys:** `seg_gpu_devices_select` (offending); canonical `seg_gpu_devices`, `seg_gpu_device`
- **Stage / mode:** Segment / **A + B**
- **Buggy location (`main`):**
  - Collector persists it: `bfs2/ui/streamlit_app/widget_collectors.py:303`.
  - It is a derived multiselect, **cleared** by sync regex `bfs2/ui/streamlit_app/state.py:376` (`r"^seg_gpu_devices_select$"`); canonical keys `seg_gpu_devices`/`seg_gpu_device` at `state.py:451`-`452`.
- **Why it's wrong:** human-readable GPU labels written under a non-registry key, polluting the CSV (mode A/B).
- **Target fix:** drop `seg_gpu_devices_select` from the collector; persist only `seg_gpu_devices`/`seg_gpu_device`.
- **Acceptance:** CSV no longer contains `seg_gpu_devices_select`; GPU selection still round-trips via the canonical keys.

#### WPS-H7 — Post-Filtering tab (`track_*` filters): verify the adapter/CLI consumption path (mode F — orchestrator is NOT the consumer)
- **Param keys:** `track_min_length`, `track_max_length`, `track_min_displacement`, `track_max_displacement`, `track_start_before`, `track_end_after`, `track_max_gap_frac`, `track_remove_edge`, `track_remove_incomplete`, `track_remove_div_artifacts`
- **Stage / mode:** Track / **F (lower confidence — likely a forwarding gap, not fully dead)**
- **Reframed on fresh main.** These keys **are registered** (`bfs2/config/_default_params.py:2214`-`:2268`) and **are consumed downstream** — they are simply **not read by `bfs2/tracking/orchestrator.py`** (that is not the consumer). Do **not** reimplement filtering from scratch; instead **verify the existing adapter/CLI path applies these filters end-to-end** and repair it where it breaks.
- **Buggy / consumer locations (`main`):**
  - Widgets in `bfs2/ui/streamlit_app/pages/track.py` (e.g. `track_min_length` widget `:1875`).
  - Registered: `track_min_length` at `bfs2/config/_default_params.py:2214` (block `:2214`-`:2268`).
  - Real consumers (verified): `bfs2/adapters/params_adapter.py:266` (`min_track_length=_get_param(params, "track_min_length", 3)`), `bfs2/cli.py:3285`, `bfs2/ui/streamlit_app/pages/track.py:2417` (`min_track_length=get_param(params, "track_min_length", 3)`), `bfs2/ui/streamlit_app/actions/pipeline_actions.py:264` (`get_state("track_min_length", 3)`).
  - Name bridge: `bfs2/cli_parity.py:46` maps `"min_track_length": "track_min_length"`.
  - **`bfs2/api.py` has NO occurrence of `track_min_length`** (the audit's `api.py:1064`-`:1072` citation was bogus — removed). The orchestrator's `post_filter_max_dpf`/`post_filter_max_disp_cv` are *different* keys and not these UI filters.
- **Why it might be wrong:** if the adapter/CLI path does not wire every one of these keys through to the actual filtering step, some filters silently no-op. The gap (if any) is a forwarding gap in the adapter/CLI path, not a missing feature.
- **Target fix:** **confirm** each of the 10 keys flows GUI→CSV→`params_adapter`/`cli`→the filter step and is actually applied to the output; **repair** any key that drops out along that path (e.g. a key the adapter never reads). Do not add a new orchestrator consumer unless the adapter path is shown to be the wrong home.
- **Acceptance:** for each filter key, an end-to-end test shows the persisted value changes the filtered track output via the adapter/CLI path; document which keys (if any) were genuinely unwired and were repaired.

#### WPS-H8 — `track_global_window`, `track_split_on_outlier_step`, `track_outlier_k_sigma`: verify auto-tuner/adapter forwarding (mode F — orchestrator is NOT the direct consumer)
- **Param keys:** `track_global_window`, `track_split_on_outlier_step`, `track_outlier_k_sigma`
- **Stage / mode:** Track / **F (lower confidence — verify forwarding, not "dropped")**
- **Reframed on fresh main.** These keys **are registered** (`bfs2/config/_default_params.py:2144`, `:2170`, `:2176`) and **are consumed** via the widgets and the auto-tuner — they are **not read directly in `bfs2/tracking/orchestrator.py`**. The earlier claim that "`TrackingRequest` has no such fields and they never reach the runner" is **incorrect** and has been removed.
- **Buggy / consumer locations (`main`):**
  - Registered: `track_global_window` `bfs2/config/_default_params.py:2144` (Value `"6"`), `track_split_on_outlier_step` `:2170`, `track_outlier_k_sigma` `:2176`.
  - Consumers (verified): `track.py` widgets; collectors `bfs2/ui/streamlit_app/widget_collectors.py:556` (`track_global_window`), `:562` (`track_split_on_outlier_step`), `:563` (`track_outlier_k_sigma`); auto-tuner presets `bfs2/tracking/auto_tuner.py:294`-`:297` (and `:307`-`:310`).
  - **`bfs2/api.py` has NO occurrence of `track_global_window`** (the prior api.py claim was bogus — removed).
- **Why it might be wrong:** the real question is whether the **auto-tuner / adapter path forwards** the persisted `track_*` values into the active tracker configuration (vs. the auto-tuner overriding them with its own presets). If forwarding is missing, the user's values are ignored in favor of preset/auto values.
- **Target fix:** **verify** that `track_global_window`/`track_split_on_outlier_step`/`track_outlier_k_sigma` from the CSV are forwarded through the auto-tuner/adapter path to the tracker; **repair the forwarding** if a key is overridden or dropped. Do not assert they are silently dropped without confirming the auto-tuner/adapter path.
- **Acceptance:** an end-to-end test shows each persisted value influences the tracker config through the auto-tuner/adapter path; document any forwarding gap found and repaired.

#### WPS-H9 — `pheno_split_*` (UI/collector) vs `phenotype_split_*` (registry/runner) (mode B — key-mismatch, not missing-from-registry)
- **Param keys:** UI/collector `pheno_split_*` → runner `phenotype_split_*`
- **Stage / mode:** Track / **B**
- **Buggy location (`main`):**
  - Collector writes `pheno_split_*`: `bfs2/ui/streamlit_app/widget_collectors.py:613`-`618` (`pheno_split_predictions_model`, `pheno_split_preset`, `pheno_split_from_labels`, `pheno_split_to_labels`, `pheno_split_confidence`, `pheno_split_tracking_folder`).
  - Orchestrator reads `phenotype_split*`: `bfs2/tracking/orchestrator.py:580`-`602` (`phenotype_split` `:580`, `phenotype_split_predictions` `:587`, `phenotype_split_transitions` `:590`, `phenotype_split_confidence` `:592`). The `phenotype_split*` keys **are registered** at `bfs2/config/_default_params.py:2183`-`:2204` — so this is **key-mismatch, not missing-from-registry**.
  - UI tab calls the splitter directly and never persists the registry keys.
- **Why it's wrong:** in-pipeline phenotype split is unreachable from the UI (mode B).
- **Target fix:** rename UI/collector keys to `phenotype_split_*` (and map preset/labels to the registry's `phenotype_split_predictions`/`_transitions`/`_confidence`); persist them so the orchestrator path works headless.
- **Acceptance:** UI phenotype-split settings appear under `phenotype_split_*` in the CSV and drive `bfs2/tracking/orchestrator.py:580`+; round-trip test.

#### WPS-H10 — `feat_skip_existing` (UI) vs `feat_skip_if_exists` (runner) (mode A + B)
- **Param keys:** UI `feat_skip_existing` ↔ runner `feat_skip_if_exists`
- **Stage / mode:** Features / **A + B**
- **Buggy location (`main`):**
  - UI widget `bfs2/ui/streamlit_app/pages/features.py:576`, read at `:1884`.
  - Runner expects `feat_skip_if_exists`: `bfs2/features/batch_processor.py:2374` `skip_if_exists = str(params.get("feat_skip_if_exists", "False")).lower() in (...)`. (`bfs2/api.py:1458` does map `"feat_skip_if_exists": getattr(request, "skip_existing", False)` on fresh main — but the UI persists `feat_skip_existing`, a *different* key, so the toggle never reaches the runner.)
  - `feat_skip_existing`/`feat_skip_if_exists` **absent** from `bfs2/config/_default_params.py` (verified on fresh main).
- **Why it's wrong:** the skip-if-exists toggle never reaches the runner; also missing from the registry (mode A + B).
- **Target fix:** standardize on **one** key across UI/api/runner (recommend `feat_skip_if_exists`), update `features.py` to read/write it, and register it in `DEFAULT_PARAMS` (Stage `features`, default `false`).
- **Acceptance:** toggling the UI checkbox flips the runner's skip behavior; single key present in registry; round-trip + mapping test.

#### WPS-H11 — mask-set + CSV-compression keys (mode A)
- **Param keys:** `feat_csv_compression`, `feat_masks_count`, `feat_mask_dir_{i}`, `feat_mask_pattern_{i}`, `feat_mask_label_{i}`
- **Stage / mode:** Features / **A**
- **Buggy location (`main`):**
  - Written `bfs2/ui/streamlit_app/pages/features.py:1245` (`feat_masks_count`), `:1440` (`feat_csv_compression`).
  - Read `bfs2/ui/streamlit_app/pages/features.py:1791` (`feat_masks_count`), `:2120` (`feat_csv_compression`); also consumed by the CLI feature path.
  - All **absent** from `bfs2/config/_default_params.py` (verified for `feat_csv_compression`, `feat_masks_count`).
- **Why it's wrong:** mask-set selection + CSV compression dropped on Save / not hydrated (mode A).
- **Target fix:** register `feat_csv_compression` and `feat_masks_count` in `DEFAULT_PARAMS`; for the indexed `feat_mask_dir_{i}`/`feat_mask_pattern_{i}`/`feat_mask_label_{i}` either register a fixed max-count of indexed rows **or** serialize the mask set into a single registered blob key (recommend a single JSON blob, e.g. `feat_mask_sets`). Add migration.
- **Acceptance:** mask-set selection + CSV compression survive Save/reload and reach the runner/CLI; round-trip test (including the blob/indexed form chosen).

#### WPS-H12 — `cls_use_balanced_weights`, `cls_ann_file_mode`, `cls_ann_existing_file` (mode A)
- **Param keys:** `cls_use_balanced_weights`, `cls_ann_file_mode`, `cls_ann_existing_file`
- **Stage / mode:** Classification / **A**
- **Buggy location (`main`):**
  - Widgets `bfs2/ui/streamlit_app/pages/classification.py:803` (`cls_ann_file_mode`), `:822` (`cls_ann_existing_file`), `:1188` (`cls_use_balanced_weights`).
  - Consumed `classification.py:810`/`:888`/`:890` and `:1200`.
  - All three **absent** from `bfs2/config/_default_params.py` (verified).
- **Why it's wrong:** balanced weights + annotation file-mode lost across reload/save (mode A).
- **Target fix:** register all three in `DEFAULT_PARAMS` (Stage `classification`/`classify` matching existing `cls_*` rows) and include them in the classification save path. Add migration.
- **Acceptance:** the three keys round-trip GUI→CSV→reload; present in registry; round-trip test.

#### WPS-H13 — `post_selected_tiff_folders` orphan key (mode B)
- **Param keys:** collector `post_selected_tiff_folders` → canonical `post_selected_tiff_targets`
- **Stage / mode:** Postproc / **B**
- **Buggy location (`main`):**
  - Collector writes `post_selected_tiff_folders`: `bfs2/ui/streamlit_app/widget_collectors.py:900`.
  - Everything else uses `post_selected_tiff_targets`: collector list `widget_collectors.py:74`, registry row `bfs2/config/_default_params.py:2672`, plus the UI/sync/CLI paths.
- **Why it's wrong:** `collect_all_widgets`/`save_all` writes an orphan key; the selection never reaches `convert_folder` (mode B).
- **Target fix:** rename the collector key at `widget_collectors.py:900` to `post_selected_tiff_targets`.
- **Acceptance:** CSV contains only `post_selected_tiff_targets`; selection reaches the converter; round-trip test.

#### WPS-H14 — `post_zarr_format`, `post_compression_backend` label coercion (mode D / S4)
- **Param keys:** `post_zarr_format`, `post_compression_backend`
- **Stage / mode:** Postproc / **D**
- **Buggy location (`main`):**
  - `bfs2/ui/streamlit_app/pages/postprocessing.py:955` stores label `"v2 (napari compatible)"`; `:1092` stores label `"Blosc Zstd (default)"`. Both keys **are** registered (`bfs2/config/_default_params.py:2654` `post_zarr_format`, `:2634` `post_compression_backend`) — so this is **mode D (label-coercion), not missing-from-registry**.
  - The UI derives canonical values locally (`postprocessing.py:960` → `2`/`3`; `:1097` → `blosc`/`nvcomp`) but **persists the label** under the widget key; the CLI parses the CSV raw.
- **Why it's wrong:** headless postprocess gets non-canonical strings → int parse fails / backend ≠ `blosc`/`nvcomp` (mode D).
- **Target fix:** persist the **canonical** value (`2`/`3` for `post_zarr_format`; `blosc`/`nvcomp` for `post_compression_backend`); map label↔canonical in the UI only. Add `migrate_params_csv` heal that converts existing label values to canonical.
- **Acceptance:** CSV stores `2`/`3` and `blosc`/`nvcomp`; UI still shows friendly labels; migration converts old label CSVs; round-trip + migration test.

#### WPS-H15 — `post_manifest_grouping`, `post_include_performance_report_artifacts`, `post_include_config_artifacts` (mode A + F)
- **Param keys:** `post_manifest_grouping`, `post_include_performance_report_artifacts`, `post_include_config_artifacts`
- **Stage / mode:** Postproc / **A + F**
- **Buggy location (`main`):**
  - Widgets in `bfs2/ui/streamlit_app/pages/postprocessing.py`.
  - All three **absent** from `bfs2/config/_default_params.py` (verified on fresh main).
  - The CLI **does** read `post_manifest_grouping` at `bfs2/cli.py:3532` (`manifest_grouping=optional_param("post_manifest_grouping", default="per_scene") or "per_scene"`), but because the key is unregistered it is dropped on Save before the CLI ever sees it; the two artifact toggles are not honored by the CLI.
- **Why it's wrong:** lost on Save (mode A); even when present, headless ignores them (mode F).
- **Target fix:** register the three keys in `DEFAULT_PARAMS` (Stage `postprocess`); teach the CLI `_do_postprocess` to honor them.
- **Acceptance:** keys round-trip; CLI changes artifact output when toggled; round-trip + CLI honor test.

#### WPS-H16 — `viz_image_sources`, `viz_mask_sources` not registered (mode A)
- **Param keys:** `viz_image_sources`, `viz_mask_sources`
- **Stage / mode:** Visualize / **A**
- **Buggy location (`main`):**
  - Widgets `bfs2/ui/streamlit_app/pages/visualize.py:720`-`731` (`viz_image_sources`), `:789`-`800` (`viz_mask_sources`).
  - Parsers exist in sync: `bfs2/ui/streamlit_app/state.py:428`-`429` (comma-split lambdas) but there is **no** registry row.
- **Why it's wrong:** napari source picks not round-tripped; lost on Save/reload (mode A).
- **Target fix:** add `DEFAULT_PARAMS` rows for both (Stage `visualize`, comma-delimited default `""`).
- **Acceptance:** both keys survive Save/reload via the existing comma-split parsers; round-trip test.

#### WPS-H17 — Pipeline Run-tab flags + visualize stage + scene selection (mode B/F)
- **Param keys:** `pipeline_run_visualize`; `pipeline_dry_run`, `pipeline_continue_from`, `pipeline_force_rerun`, `pipeline_checkpoints`; `pipeline_selected_scenes`, `pipeline_scenes`
- **Stage / mode:** Pipeline / **B + F**
- **Buggy location (`main`):**
  - `pipeline_run_visualize` widget `bfs2/ui/streamlit_app/pages/pipeline.py:352`, `:363`; it is **not** in `PIPELINE_STAGE_MAPPING` (`pipeline.py:756`, which lists only preprocess/segment/features/classify/track/plugins/postprocess) → visualize stage is fiction.
  - Run-tab flags use plain `st.checkbox`/`st.selectbox` (session-only), e.g. `pipeline_dry_run` at `pipeline.py:570` — never persisted/hydrated.
  - Scene selection: `pipeline.py:238` persists `pipeline_selected_scenes` but `_build_file_infos` ignores it (cosmetic).
- **Why it's wrong:** Run-tab flags never persist/hydrate (mode B); visualize stage is a non-functional fiction; scene filter is cosmetic (mode F).
- **Target fix:** bind the Run-tab flags via `sm.*` helpers with matching `param_name` (and register them); either remove the visualize stage or realize it (add to `PIPELINE_STAGE_MAPPING` + a real runner); consume the saved `pipeline_selected_scenes`/`pipeline_scenes` in `_build_file_infos`.
- **Acceptance:** Run-tab flags survive reload; visualize stage is either gone or actually runs; scene filter changes which scenes process; round-trip tests for each persisted flag.

#### WPS-H18 — `br_path` never set_param'd (mode B + F)
- **Param keys:** `br_path` (canonical) vs UI state `br_path_input`
- **Stage / mode:** Load Data / **B + F**
- **Buggy location (`main`):**
  - Widget writes only `set_state("br_path_input", ...)`: `bfs2/ui/streamlit_app/pages/load_data.py:361`, `:1676`.
  - Collector + runners expect `br_path`: `bfs2/ui/streamlit_app/widget_collectors.py:757`, read in `bfs2/preprocessing/orchestrator.py:1055`.
- **Why it's wrong:** the black-reference path stays empty in the CSV (mode B + F).
- **Target fix:** call `set_param("br_path", ...)` alongside `set_state("br_path_input", ...)` everywhere the BR path is committed.
- **Acceptance:** setting a BR path in the UI writes `br_path` to CSV and the preprocessing runner uses it; round-trip test.

#### WPS-H19 — `nuclei_channel_index_secondary`, `tiff_scene_layout`, `tiff_filename_regex` omitted from collector (mode F)
- **Param keys:** `nuclei_channel_index_secondary`, `tiff_scene_layout`, `tiff_filename_regex`
- **Stage / mode:** Load Data / **F**
- **Buggy location (`main`):**
  - Set via `set_param` on Apply: `bfs2/ui/streamlit_app/pages/load_data.py:2601` (`nuclei_channel_index_secondary`); `tiff_filename_regex`/`tiff_scene_layout` read via `get_param` at `:488`/`:489` (and `:541`/`:544`).
  - Omitted from `collect_load_data_widgets` (`bfs2/ui/streamlit_app/widget_collectors.py`).
- **Why it's wrong:** a later `batch_update_params(collect_load_data_widgets())` can overwrite/stale these (mode F).
- **Target fix:** add the three keys to `collect_load_data_widgets()`.
- **Acceptance:** after a load-data collect+save, the three keys retain their applied values; round-trip test.

#### WPS-H20 — `crop_timepoint` off-by-one + `crop_threshold_mode` vocabulary (mode B + D)
- **Param keys:** `crop_timepoint`, `crop_threshold_mode`
- **Stage / mode:** Load Data / **B + D**
- **Buggy location (`main`):**
  - `crop_timepoint` registered at `bfs2/config/_default_params.py:131`; sync seeds 0-based vs the 1-based widget; the collector only does the `-1` conversion for the CSV-mode widget.
  - `crop_threshold_mode` registry row is at `bfs2/config/_default_params.py:158` with default `"percentile"`, but the reader uses a **different default and capitalized vocabulary**: `bfs2/preprocessing/crop.py:256` `threshold_mode = roi_params.get("crop_threshold_mode", "Auto (robust)")` then matches `"Percentile"`/`"Otsu"`/`"Manual Intensity"` with a default branch of `"Auto (robust)"`. Note the **reader default `"Auto (robust)"` vs registry default `"percentile"`** mismatch.
- **Why it's wrong:** off-by-one timepoint in Single Path (mode B); the CSV's lowercase `"percentile"` never matches `"Percentile"`, so it silently falls through to the robust threshold instead of percentile (mode D).
- **Target fix:** mirror the `+1`/`-1` conversion for the canonical `crop_timepoint` key across both single-path and CSV-mode paths; align the `crop_threshold_mode` vocabulary (pick canonical lowercase tokens in both registry and `crop.py`, or capitalize the registry default) and add a `migrate_params_csv` heal for legacy values.
- **Acceptance:** Single-Path timepoint matches the displayed 1-based value; `crop_threshold_mode="percentile"` actually selects the percentile path in `crop.py`; round-trip + a `crop.py` branch test; migration test.

#### WPS-H21 — `channel_name_map` not registered (mode A)
- **Param keys:** `channel_name_map`
- **Stage / mode:** Load Data / **A**
- **Buggy location (`main`):**
  - `set_param("channel_name_map", json.dumps(...))` at `bfs2/ui/streamlit_app/pages/load_data.py:415` and `:1990`.
  - Read at `bfs2/preprocessing/black_reference.py:2617`.
  - **Absent** from `bfs2/config/_default_params.py` (verified on fresh main).
- **Why it's wrong:** the channel-name map is not rehydrated on reload → BR channel matching degrades (mode A).
- **Target fix:** register `channel_name_map` in `DEFAULT_PARAMS` (Stage `io`/`load_data`, default `""` holding a JSON blob). Add migration.
- **Acceptance:** the map survives Save/reload and BR channel matching uses it; round-trip test (JSON blob).

#### WPS-H22 — `crop_z_min`…`crop_x_max` dead collector entries (mode F)
- **Param keys:** `crop_z_min`, `crop_z_max`, `crop_y_min`, `crop_y_max`, `crop_x_min`, `crop_x_max`
- **Stage / mode:** Load Data / **F**
- **Buggy location (`main`):**
  - Listed in collector: `bfs2/ui/streamlit_app/widget_collectors.py:377`-`382` and `:795`-`800`.
  - Bounds are only ever written to the filelist/dataset_df, never to session/params; the preprocessing orchestrator reads them from the filelist.
- **Why it's wrong:** the collector entries are dead — the bounds live only in the filelist (mode F).
- **Target fix:** remove the crop-bound keys from the collector (filelist is the source of truth) **or** mirror the bounds into params for consistency. Recommend removing the dead collector entries.
- **Acceptance:** the collector no longer emits unbacked `crop_*` bound rows (or they are consistently mirrored); the filelist remains the authoritative source; a test asserts no orphan crop-bound rows after collect/save.

#### Phase 1 — validation of correctness

Run after each task and again at end of phase:

1. **Lint/type:** `ruff check bfs2/` and `mypy bfs2/` — no new errors vs the pre-task baseline.
2. **Config tests:** `pytest tests/test_config/test_params_io.py -q` (round-trip, migration, `get_param` coercion) and any `parameter_schema` tests (`pytest tests/test_config -q`).
3. **Per-stage tests:** the relevant subset, e.g. `pytest tests/test_preprocessing -q` (H1/H2/H20), `pytest tests/test_segmentation -q` (H3–H6), `pytest tests/test_tracking -q` (H7–H9), `pytest tests/test_features -q` (H10/H11), and CLI tests for H13–H15/H17.
4. **Param round-trip assertion (add as regression tests):** for each fixed key, assert the full loop equals the widget value:

```python
# widget value -> batch_update_params -> CSV -> reload -> get_param -> runner-forwarded value
from bfs2.config.params_io import load_params_csv, get_param, migrate_params_csv

def assert_roundtrip(tmp_csv, key, widget_value, expected_runner_value):
    # 1. persist as the collectors would (bool->'true'/'false', list->comma-join)
    persist_via_batch_update(tmp_csv, {key: widget_value})
    # 2. reload from disk
    params = load_params_csv(tmp_csv)
    # 3. safe read as the runner should do it
    assert get_param(params, key, _DEFAULT_FOR[key]) == expected_runner_value
    # 4. for keys with migration, also assert heal on an empty/legacy CSV
```

   Mirror the existing style in `tests/test_config/test_params_io.py` (load/save round-trip, default bootstrap, header validation, `get_param` coercion, legacy migration).

---

### Phase 2 — MEDIUM severity

Group into small per-subsystem commits. Use the same task-block discipline; abbreviated here.

- **WPS-M-PRE1 — `denoise_black_offset` default mismatch (mode D).** Registry default `0` (`bfs2/config/_default_params.py:568`) vs runner default `100` (`bfs2/preprocessing/denoise_parallel.py:1028`). Fix: make registry and runner agree (decide canonical default; recommend matching the documented runner intent), migrate.
- **WPS-M-PRE2 — `zatt_boost_only` collected but never read (mode F).** Read path absent in `bfs2/preprocessing/z_attenuation.py`. Fix: wire it or remove from collector + registry.
- **WPS-M-S3 — sticky-override guard (mode E, systemic).** Narrow `_collect_from_session` (`bfs2/ui/streamlit_app/widget_collectors.py:61`, reconcile `~:84`-`:100`) so a freshly-changed widget wins over the stale params-dict value. Add an explicit unit test for the reconcile decision.
- **WPS-M-SEG1 — persisted-but-unread seg knobs (mode F).** `seg_gpu_roi`, `seg_roi_timeout`, `seg_skip_roi_if_slow`, `seg_roi_temporal_smoothing`/`seg_roi_smoothing_window`, crop-preprocess block (`seg_enable_crop_preprocessing`, `seg_crop_*`), `seg_merged_threshold`/`_min`/`_max`/`reseg_method`, `seg_use_gpu_filtering`, `seg_resize_method`, `seg_write_async`, `seg_io_max_workers`, `seg_verbose_logging`, `seg_debug_mode`. Fix: wire or remove (decide per key); document decisions.
- **WPS-M-SEG2 — legacy `seg_nuclei_2d_*`/`seg_cell_2d_*` collector keys can stale-overwrite (mode E).** Fix: drop legacy collector entries.
- **WPS-M-TRK1 — `track_save_merged_masks`/`track_save_mitosis_masks` missing from registry (mode A).** Fix: register.
- **WPS-M-TRK2 — `track_search_radius` "auto" sentinel vs numeric widget (mode D/E).** Fix: normalize sentinel handling; migrate.
- **WPS-M-TRK3 — `track_debug` vs orchestrator `debug_mode` (mode B).** Fix: align key.
- **WPS-M-TRK4 — `track_gap_closing`/`track_max_gap` vs un-prefixed `gap_closing`/`max_gap` (mode B).** Fix: map/rename.
- **WPS-M-TRK5 — ~30 phantom collector keys with no widget/registry (orphan CSV rows).** Fix: remove dead collector entries (enumerate during execution; record the list in the results file).
- **WPS-M-FEAT1 — `cp_neighbor_mask` written but unused (mode F).** Fix: wire or remove.
- **WPS-M-FEAT2 — `feat_compartment_encoding`, `feat_mask_type` in UI/registry but no runner read (mode F).** Fix: wire or remove.
- **WPS-M-CLS1 — singular `cls_annotation_image_source`/`_mask_source` never written (plural used) (mode B).** Fix: standardize on the plural keys.
- **WPS-M-CLS2 — `classify_type` duplicate of `cls_model_type` (mode B).** Fix: collapse to one key.
- **WPS-M-CLS3 — `classification_model_dir` not in registry (mode A).** Fix: register.
- **WPS-M-POST1 — `post_full_xy_chunk`/`post_full_z_chunk`/`post_gpu_batch_size` not all passed on the CLI path (mode F, partial).** Fix: forward all on the CLI path.
- **WPS-M-POST2 — `post_selected_channels` dead (mode F).** Fix: wire or remove.
- **WPS-M-POST3 — collector omits most conversion/manifest keys (mode F/A).** Fix: add the missing keys to the postproc collector.
- **WPS-M-VIZ1 — Napari Display Options not forwarded to the subprocess (mode F).** `viz_colormap`, `viz_auto_contrast`, `viz_3d`, `viz_label_colormap`, `viz_tracks_display`, `viz_outlines` persisted but not passed to the Napari launch script. Fix: pass them to the launch script (see Not-fully-traced caveat — there is no subprocess runner today).
- **WPS-M-VIZ2 — most `viz_*` annotation/source keys not in registry (mode A).** Fix: register.
- **WPS-M-PIPE1 — `csv_filepath` not in registry (mode A).** Fix: register.
- **WPS-M-PIPE2 — `pipeline_postprocess_*` sub-flags and `batch_*` knobs dead (mode F).** Fix: wire or remove.

#### Phase 2 — validation of correctness
Same battery as Phase 1: `ruff check bfs2/`, `mypy bfs2/`, `pytest tests/test_config -q`, plus the per-stage subsets touched (`tests/test_segmentation`, `tests/test_tracking`, `tests/test_features`, postproc/CLI tests). Add round-trip regression tests for every newly-registered or renamed key, and a reconcile-decision unit test for WPS-M-S3.

---

### Phase 3 — LOW severity / cleanup

- **WPS-L-DEAD1 — dead/unread registry params (mostly preproc & seg tuning).** `blackref_auto_detect`, `zatt_nz_samples`, `zatt_full_xy_stride`, `zatt_z_apply_chunk`, `zatt_safety_headroom`, `zatt_snr_lo_q`/`hi_q`, `zatt_read_memmap`, `zatt_tiff_compress`. Fix: confirm dead, then remove from registry or wire; document.
- **WPS-L-DEAD2 — runner-only params with no UI/registry.** `denoise_save_raw`, `denoise_shard_min_tp` (`bfs2/preprocessing/denoise_parallel.py:1082`). Fix: register if user-facing, else leave with an inline note.
- **WPS-L-DEFMISMATCH — widget-vs-registry default mismatches.** `feature_output_format` (parquet/csv), `feat_split_tp`, `track_global_window` (widget `5` vs registry `6` at `bfs2/config/_default_params.py:2144`). Fix: align defaults.
- **WPS-L-TYPO — `crop_enable` typo.** `bfs2/ui/streamlit_app/pages/features.py:1039` reads `get_param(params, "crop_enable", False)` but the registry key is `crop_enabled` (`bfs2/config/_default_params.py:94`; also read correctly at `features.py:116`). The typo always returns the `False` default. Fix: use `crop_enabled`.

#### Phase 3 — validation of correctness
`ruff check bfs2/`, `mypy bfs2/`, full `pytest -q` (or at minimum `tests/test_config` + every stage subset). No behavior change expected for pure-removal tasks beyond CSV row count; assert that removed keys no longer appear in a freshly-saved CSV.

---

## 5. NOT-fully-traced caveats (carry forward verbatim; verify before acting)

- **Visualization has no subprocess runner.** Most `export_*`/`fig_*`/`proj_*`/`heatmap_*`/`montage_*` keys are read **live at button-click**, not from a runner. Napari display options are persisted but **not** passed to the launch script. Treat WPS-M-VIZ1 as "add forwarding to the launch script," and do not assume a runner exists.
- **CLI-only consumption of some `post_*` flags** (`post_full_*`, `post_gpu_batch_size`) was only **partially traced** (WPS-M-POST1). Confirm the full CLI path before changing.
- **Plugin multiselect runtime typing.** `cli.py:334`-`336` assigns raw strings without splitting — a possible mode-D at plugin run time, depending on each plugin. Investigate per-plugin before changing.
- **Plugins path is CLEAN.** The `plugin_<id>_<key>` convention (incl. the spheroid plugin) was traced and verified clean — **no plugin tasks** in this plan. `save_params_csv_simple` explicitly preserves `plugin_*` rows (`bfs2/ui/streamlit_app/params.py:288`-`292`).

---

## 6. Execution protocol (dynamic workflow mode)

1. **One logical commit per task** (or per small same-subsystem task group). Conventional-commit messages, e.g. `fix(config): register denoise advanced keys in DEFAULT_PARAMS (WPS-H2)`.
2. **Do not break existing tests.** Run the relevant subset before and after; never delete or weaken an assertion to make it pass.
3. **Idempotency.** Each task must be safe to re-run; check the registry/collector first and skip if already applied.
4. **Run validation after each phase** (Section 4 validation subsections) and record exact commands + counts.
5. **Record results** in `docs/WIDGET_PARAM_SYNC_VALIDATION_RESULTS.md` under the matching Task ID: files+lines changed, validation commands run, pass/fail counts, regression test path::name, and the commit hash.
6. **Branch/PR discipline.** Fixes target `main` via PRs. Keep each PR scoped to a phase or subsystem; reference the Task IDs in the PR body.
7. **Round-trip proof.** For every fixed widget, paste the round-trip assertion output (GUI→CSV→runner) into the results file's round-trip-proof section.

---

## Appendix: Fresh-main verification notes

Every cited line below was re-checked against the **fresh authoritative `main`** at `C:\dev\BFS2_main_source\BFS` (branch `main`, HEAD `633e96f6`, `== origin/main`) with `git -C "C:\dev\BFS2_main_source\BFS" --no-pager grep -n <symbol> -- <path>`. "✓" = matches fresh main. Where this differs from the earlier (stale-checkout) revision of this plan, the change is shown as `was → now`.

### Central machinery
- `bfs2/config/_default_params.py` — `DEFAULT_PARAMS` registry present. ✓
- `bfs2/ui/streamlit_app/state.py:343` `sync_widget_state_from_params`; iterate `DEFAULT_PARAMS` at `:461`; "SYNC COMPLETE" at `:499`. ✓
- `bfs2/ui/streamlit_app/pages/preprocessing.py:161` `_typed_param_default`; `:162` `_PARAM_DEFAULTS.get(param_name, "")`; used `:235`. ✓ (was 145/146/219 → 161/162/235)
- `bfs2/ui/streamlit_app/widget_collectors.py:61` `_collect_from_session`; sticky reconcile block `~:84`-`:100` (`if params_val != ss_str: value = params_val`). ✓
- `bfs2/ui/streamlit_app/params.py:189` `batch_update_params`. ✓
- `bfs2/ui/streamlit_app/params.py:260` `save_params_csv_simple` (body `:275`-`:303`); DEFAULT_PARAMS-only loop `:277`; plugin preserve `:288`-`:292`. ✓ (loop was 276 → 277)
- `bfs2/config/params_io.py:286` `get_param` (body `:286`-`:309`; returns default if missing OR `""`). ✓
- `bfs2/config/params_io.py:146` `migrate_params_csv`. ✓

### Reference fix (UNMERGED branch `fix/denoise-zstd-compression`) vs main
- **On `main` the zstd bug is STILL OPEN:** `bfs2/preprocessing/denoise_parallel.py:977` reads the buggy `compression = str(params.get("denoise_compression", "zstd"))`, and `denoise_compression` is **absent** from `DEFAULT_PARAMS`. ✓ (confirmed on fresh main)
- The hardened read `... or "zstd").strip() or "zstd"`, the `DEFAULT_PARAMS` row, and the `migrate_params_csv` heal exist **only on the unmerged branch** `fix/denoise-zstd-compression` — not on `main`.

### H-series (all verified on fresh main)
- **H1:** `denoise_parallel.py:980` (`denoise_cudnn_benchmark`), `:1067` (`denoise_force_device_sharding`); both absent from registry. ✓
- **H2:** `denoise_parallel.py` `:978` `denoise_max_inflight`, `:979` `denoise_save_queue_depth`, `:981` `denoise_use_bfloat16`, `:982` `denoise_compile_model`, `:983` `denoise_use_tensorrt`, `:987` `denoise_trt_cache_dir`; `zatt_input_source` reads `preprocessing/orchestrator.py:1548/2576/3369`; all 7 absent from registry; `parameter_schema.py:106` `denoise_save_queue_depth`, `:123` `denoise_use_tensorrt`. ✓ (zatt was 1533/2561/3354/3365 → 1548/2576/3369)
- **H3:** `segment.py:840/849` `seg_load_from_seg_crops`, `:934` `seg_fix_fragments_before`, `:945` `seg_fix_fragments_after`, `:956` `seg_fragment_max_pct` (page `get_param` `:2943`-`:2947`); orchestrator reads `segmentation/orchestrator.py:2031` (`seg_load_from_seg_crops`), `:2077`/`:2078`/`:2079` (fragments); all 4 absent from registry. ✓ (orchestrator was 1900/1912-1914 → 2031/2077-2079)
- **H4:** `seg_cell_method` registered `_default_params.py:1145`; widgets `segment.py:721/1253/2591`; orchestrator cyto path uses `seg_method`/`seg_stitch_*`/`seg_flow_*`, no `seg_cell_method`. ✓ → **mode F/B, not A**. (widgets were 710/1242/2580 → 721/1253/2591)
- **H5:** `seg_multi_roi_enable` `_default_params.py:1395`, `seg_multi_roi_max_components` `:1401`; widgets `segment.py:1200/1205` (preview `:2900/2901`); orchestrator only `detect_roi_smart` (`segmentation/orchestrator.py:2716`, import `:50`), no multi-ROI call. ✓ → **mode F, not A**. (widgets were 1189/1194 → 1200/1205; orch detect_roi_smart was 2547 → 2716)
- **H6:** collector `widget_collectors.py:303` `seg_gpu_devices_select`; cleared by `state.py:376` regex; canonical `state.py:451/452`. ✓
- **H7 (reframed):** registered `track_min_length` `_default_params.py:2214` (block `:2214`-`:2268`); widget `track.py:1875`. **Consumed** via `adapters/params_adapter.py:266`, `cli.py:3285`, `track.py:2417`, `actions/pipeline_actions.py:264`; name bridge `cli_parity.py:46` (`min_track_length`↔`track_min_length`). **NOT read by `tracking/orchestrator.py`** and **NO `track_min_length` in `api.py`** (audit's `api.py:1064-1072` was bogus). ✓
- **H8 (reframed):** registered `track_global_window` `_default_params.py:2144` (Value "6"), `track_split_on_outlier_step` `:2170`, `track_outlier_k_sigma` `:2176`; collectors `widget_collectors.py:556/562/563`; auto-tuner `tracking/auto_tuner.py:294`-`:297` (and `:307`-`:310`). **NOT read directly in `tracking/orchestrator.py`**; **NO `track_global_window` in `api.py`** (prior TrackingRequest/api claim was bogus). ✓
- **H9:** collector `widget_collectors.py:613`-`618` `pheno_split_*`; orchestrator reads `phenotype_split*` `tracking/orchestrator.py:580`-`602` (`:580/:587/:590/:592`); registry `phenotype_split*` `_default_params.py:2183`-`2204`. ✓ → **mode B (key-mismatch), registry present**. (orch was 565-577 → 580-602; registry was 2183-2201 → 2183-2204)
- **H10:** widget `features.py:576` `feat_skip_existing` (read `:1884`); runner `batch_processor.py:2374` `feat_skip_if_exists`; `api.py:1458` maps `feat_skip_if_exists` (present on fresh main, but UI persists the different key `feat_skip_existing`); both UI/runner keys absent from registry. ✓ (was features 568/1876 → 576/1884)
- **H11:** `features.py:1245` `feat_masks_count`, `:1440` `feat_csv_compression`; reads `:1791/:2120`; both absent from registry. ✓ (was 1237/1432/1783/2112 → 1245/1440/1791/2120)
- **H12:** `classification.py:803` `cls_ann_file_mode`, `:822` `cls_ann_existing_file`, `:1188` `cls_use_balanced_weights` (consumed `:810/:888/:890/:1200`); all absent from registry. ✓
- **H13:** collector `widget_collectors.py:900` `post_selected_tiff_folders`; canonical `post_selected_tiff_targets` (collector `:74`, registry `_default_params.py:2672`). ✓ → **mode B, registry present for the canonical key**
- **H14:** `postprocessing.py:955` `post_zarr_format` label (canonical at `:960`), `:1092` `post_compression_backend` label (canonical at `:1097`); both registered `_default_params.py:2654` (`post_zarr_format`) / `:2634` (`post_compression_backend`). ✓ → **mode D, registry present**. (was 940-948/1077-1085 → 955-960/1092-1097)
- **H15:** widgets `postprocessing.py`; `post_manifest_grouping`/`post_include_performance_report_artifacts`/`post_include_config_artifacts` absent from registry. CLI reads `post_manifest_grouping` at `cli.py:3532`. ✓ (CLI was 1810-1821 → 3532)
- **H16:** `visualize.py:720`-`731`/`:789`-`800` `viz_image_sources`/`viz_mask_sources`; parsers `state.py:428`/`:429`; no registry rows. ✓ (widgets were 672-683/741-752 → 720-731/789-800)
- **H17:** `pipeline.py:352/363` `pipeline_run_visualize` (not in `PIPELINE_STAGE_MAPPING` at `:756`); `pipeline_dry_run` plain checkbox `:570`; `pipeline_selected_scenes` persisted `:238`. ✓
- **H18:** `load_data.py:361/1676` `set_state("br_path_input")`; collector expects `br_path` `widget_collectors.py:757`; read `preprocessing/orchestrator.py:1055`. ✓ (was 348/1625 → 361/1676)
- **H19:** `load_data.py:2601` `nuclei_channel_index_secondary` set_param, `:488` `tiff_filename_regex`, `:489` `tiff_scene_layout`; omitted from `collect_load_data_widgets`. ✓ (was 2517/508/511 → 2601/488/489)
- **H20:** `crop_timepoint` registered `_default_params.py:131`; `crop_threshold_mode` registered `_default_params.py:158` (default `"percentile"`); reader `crop.py:256` `roi_params.get("crop_threshold_mode", "Auto (robust)")` — reader default `"Auto (robust)"` ≠ registry `"percentile"`, and reader matches capitalized `"Percentile"`. ✓
- **H21:** `load_data.py:415/1990` `set_param("channel_name_map", json.dumps(...))`; read `black_reference.py:2617`; absent from registry. ✓ (was 402/1939 → 415/1990)
- **H22:** collector `widget_collectors.py:377`-`382` and `:795`-`800` list `crop_z_min`…`crop_x_max`; bounds written to filelist only, orchestrator reads them from the filelist. ✓

### MEDIUM/LOW spot checks
- `denoise_black_offset` registry `"0"` (`_default_params.py:568`) vs reader default `100` (`denoise_parallel.py:1028`). ✓
- `denoise_shard_min_tp` code-only (`denoise_parallel.py:1082`), not in registry. ✓
- `track_global_window` registry `Value "6"` (`_default_params.py:2144`) vs widget default `5`. ✓
- `crop_enable` typo: `features.py:1039` `get_param(params, "crop_enable", False)` vs registry key `crop_enabled` (`_default_params.py:94`, correctly read at `features.py:116`). ✓
