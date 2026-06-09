# AllenCell Open-Issue Audit — local (un-synced) BFS repo

**Date:** 2026-06-08  ·  **Local repo:** `derekthirstrup/BFS` @ `main`  ·  **Mirror:** `AllenCell/biofile-segmentation`

Audit of all **14 open issues** on the public AllenCell mirror against the current local source of truth, to determine which are already fixed locally (and by which PR) and which still need work before syncing back.

**Method:** code + PR/git inspection only (no runtime reproduction — these are Windows-installer / GPU / `\\allen` network-path / GUI bugs not reproducible in this Linux/WSL session). Each issue was mapped to resolving PR(s) **by content, not by issue number** (AllenCell issue numbers and local PR numbers are different namespaces and collide), then a separate adversarial pass re-read the current code to try to refute each "resolved" claim.

**Legend:** ✅ fix verified present in current code · 🟡 partially fixed (gap remains) · ❌ not addressed (defect still present) · ❓ not enough detail in the issue to verify.

## Resolution update — 2026-06-08

The three **🟡 Partial** issues have had their remaining in-repo gaps fixed. Each fix lives on its own local branch (committed, **not pushed**); ruff + mypy + the new unit tests pass on all three. After review/merge these move to ✅ (network-share artifact for #245 noted as out of repo).

| Issue | Branch | Change | Tests | Verify |
|------:|--------|--------|-------|--------|
| #8 | `fix/cli-single-ometiff-preprocess` | `run_preprocessing_pipeline` now coerces a single `.tif/.tiff/.ome.tif/.ome.tiff` file to its parent dir and routes via the TIFF-directory path (mirrors batch path); "Unsupported input type" message now lists individual OME-TIFF/TIFF. | `tests/test_preprocess_single_ometiff.py` (3) | ruff/mypy/pytest ✅ |
| #237 | `fix/labelfree-silent-success-empty-pool` | All 3 LF paths now `raise` via shared `_lf_empty_pool_error` on an empty pool (was silent `(name, True, "")` in 2 of 3); each aggregation site raises `RuntimeError` on `lf_failed` instead of only `logger.warning`. | `tests/test_preprocessing/test_lf_empty_pool_failure.py` (2) | ruff/mypy/pytest ✅ |
| #245 | `fix/labelfree-source-normalization` | New shared `bfs2.utils.folder_naming.is_label_free_source()` normalizes (lowercase + strip non-alnum → compare `"labelfree"`); GUI + CLI both delegate, so `labelfree`/`Label_Free`/`LABEL-FREE` now route correctly. Network-share example CSV is out of repo — unchanged. | `tests/test_segment_page_lf_source.py` (+3) | ruff/mypy/pytest ✅ |

**Not pushed.** To ship: open a PR per branch (e.g. `/commit-push-pr` from each) and then `/sync-allencell` the merged PRs. Note #8 and #237 both touch `bfs2/preprocessing/orchestrator.py`, so merge one then rebase the other (trivial — different functions).

### Update 2 — 2026-06-08: remaining issues fixed + all PRs opened

Every codeable open issue now has a PR (branch pushed, **not merged**). All pass ruff + mypy + their new unit tests locally.

| AllenCell issue | PR | Branch | Notes |
|---:|---:|--------|-------|
| #8 | **#423** | `fix/cli-single-ometiff-preprocess` | full |
| #237 | **#424** | `fix/labelfree-silent-success-empty-pool` | Windows/GPU smoke recommended |
| #245 | **#425** | `fix/labelfree-source-normalization` | network-share CSV out of repo |
| #234 | **#426** | `fix/ui-preprocess-lf-model-dir` | full |
| #235 | **#427** | `fix/seg-gpu-runtime-fallback` | GPU lines pragma'd |
| #236 | **#428** | `fix/gpu-windows-cuda-runtime-wheels` | ⚠️ locked-Windows regen via `sync_deps.py` + Windows GPU test still needed; cu13 wheel names/pins to confirm at regen |
| #238 | **#429** | `fix/seg-empty-model-builtin-fallback` | full |
| #239 | **#430** | `fix/seg-channel-index-parse` | full |
| #241 | **#431** | `feat/seg-fail-fast-config-validation` | full |
| #242 | **#432** | `fix/preprocess-stop-and-launcher-teardown` | ⚠️ Bug B (orphan-kill on GUI close) needs a Windows packaged-GUI test |

**#243** — no PR. Self-declared placeholder ("exact field unknown — please ask the reporter to narrow this down"); repo already handles `C:\`, `C:/`, `/mnt/c/` with passing tests. **Needs reporter clarification** (which field + error) before it can be triaged.

**Merge-ordering note:** four seg branches touch `bfs2/segmentation/orchestrator.py` in *different* regions (#235 upsample/overlap; #238 ~2284; #239 ~5264; #241 new fn + entry) and #234/#242 both touch `bfs2/preprocessing/orchestrator.py` + `api.py` in different regions — merge sequentially; conflicts (if any) are trivial textual ones.

**Remaining manual follow-ups before closing mirror issues:** #236 lockfile regen + Windows GPU validation; #242 Windows orphan-kill test; #237 Windows/GPU LF smoke; #245 network-share example CSV; #243 reporter input.

## Summary

| Issue | Title | Status | Resolving PR(s) | Confidence |
|------:|-------|--------|-----------------|:----------:|
| #7 | CP3 Runner filename glob *_C0_T<num>.tif rejects single-channel OME-TIFFs | ✅ Resolved | #282 feat: add folder-of-TIFs input support with layout detection and voxel-size discovery | high |
| #8 | Headless CLI has multiple dead-ends for OME-TIFF inputs; _source_to_folder has no entry for AttenuationCorrected | 🟡 Partial | #282 feat: add folder-of-TIFs input support with layout detection and voxel-size discovery | high |
| #234 | Streamlit preprocessing UI drops `label_free_model_dir` from PreprocessRequest; orchestrator then reports `success` for a stage that was silently skipped | ❌ Not addressed | — | high |
| #235 | CuPy runtime errors abort segmentation in `upsample_masks` and `compute_overlap_matrix_gpu` — `except ImportError` is too narrow | ❌ Not addressed | — | high |
| #236 | GPU support is incomplete: cupy-cuda12x installed but nvidia-*-cu12 runtime wheels are not, so CuPy ops fail with "Failed to auto-detect CUDA root directory" on machines without CUDA Toolkit | ❌ Not addressed | — | high |
| #237 | Standalone installer doesn't install [label-free] extras; label-free silently completes with zero output and the GUI reports success | 🟡 Partial | 1c234566 fix(installer,labelfree,ui): add label-free deps to all installers; fix CR issues | high |
| #238 | Empty seg_model_nuc/seg_model_cyto raises ValueError despite CSV description promising "empty = built-in" fallback | ❌ Not addressed | — | high |
| #239 | `run_segmentation_pipeline` hardcodes `channel_idx = 0` regardless of the `channel` argument passed in | ❌ Not addressed | — | high |
| #240 | seg_skip_if_exists=True is ignored when segmentation runs via the GUI's per-timepoint loop | ✅ Resolved | f0ccb33b fix(segmentation,features): dual-GPU parallel processing, thread safety, log restructuring (no PR# in subject; added the per-file skip in segment.py discovery loop) | med |
| #241 | Segmentation re-validates Cellpose model paths on every per-timepoint call; identical config errors raised 97× per scene instead of failing fast once | ❌ Not addressed | — | high |
| #242 | No working Stop control during preprocessing; closing the GUI leaves the entire launcher chain alive | ❌ Not addressed | — | high |
| #243 | Some path fields only accept Windows-style paths (C:\...); forward-slash equivalents (C:/..., /mnt/c/...) fail | ❓ Insufficient info | — | high |
| #244 | Deselecting a scene in Load Data has no effect; downstream processing still runs on it | ✅ Resolved | #221 fix(ui,api,orchestrators): honor filelist `selected` column in segment/track/features; #222 fix(utils): scene_selection handles Windows backslash paths on Linux; #283 fix(ui): expand multi-scene files into per-scene rows in CSV-of-paths mode; #400 fix(ui): match OME-Zarr scene folders in selection filtering | high |
| #245 | Example CSV hardcoded lf_*_channel_index break for channel_count != 3 + string typo "Label Free" vs "Label-Free" silently corrupts cyto segmentation | 🟡 Partial | #204 fix(segmentation): LF composite pairing and ROI channel | high |

## What to sync / what still needs work

**✅ Fully resolved locally (3)** — sync the resolving PR(s); these can be closed on the mirror once synced:

- **#7** — CP3 Runner filename glob *_C0_T<num>.tif rejects single-channel OME-TIFFs
  - Resolving PR(s): #282 feat: add folder-of-TIFs input support with layout detection and voxel-size discovery
- **#240** — seg_skip_if_exists=True is ignored when segmentation runs via the GUI's per-timepoint loop
  - Resolving PR(s): f0ccb33b fix(segmentation,features): dual-GPU parallel processing, thread safety, log restructuring (no PR# in subject; added the per-file skip in segment.py discovery loop)
- **#244** — Deselecting a scene in Load Data has no effect; downstream processing still runs on it
  - Resolving PR(s): #221 fix(ui,api,orchestrators): honor filelist `selected` column in segment/track/features; #222 fix(utils): scene_selection handles Windows backslash paths on Linux; #283 fix(ui): expand multi-scene files into per-scene rows in CSV-of-paths mode; #400 fix(ui): match OME-Zarr scene folders in selection filtering

**🟡 Partially resolved (3)** — a fix exists but a gap remains; finish the gap *before* closing the mirror issue:

- **#8** — Headless CLI has multiple dead-ends for OME-TIFF inputs; _source_to_folder has no entry for AttenuationCorrected
  - Resolving PR(s): #282 feat: add folder-of-TIFs input support with layout detection and voxel-size discovery
  - Remaining gap: PR #282 resolved the headline defect (_source_to_folder / AttenuationCorrected) plus segment-subcommand defects #6, #7/#8b, #8/#8c, #9/#8d, and the batch/run per-file OME-TIFF dead-end (#1/#3), with a test explicitly referencing Issue #8. The user's stated "Expected Behavior" (at least one invocation runs segmentation on preprocessed/AttenuationCorrected/) is now achievable. Marked partial only because one sub-request remains unaddressed: the standalone `bfs2-cli preprocess --input_path <single.ome.tif>` entry still raises "Unsupported input type" (is_raw_format excludes .tif/.ome.tif at orchestrator.py:139-153; else-branch at 833-837), and the error message still omits OME-TIFF. To fully close: either add .tif/.ome.tif handling to the single-file preprocess entry, or update the error text. Note: PR #282 is this repo's own numbering; AllenCell issue #8 numbering is unrelated.
- **#237** — Standalone installer doesn't install [label-free] extras; label-free silently completes with zero output and the GUI reports success
  - Resolving PR(s): 1c234566 fix(installer,labelfree,ui): add label-free deps to all installers; fix CR issues
  - Remaining gap: The installer half of the issue (Fix 1) is fully resolved by PR 1c234566, plus the pool-empty error message now names the missing extra. In practice a fresh standalone install will no longer hit the missing-omegaconf scenario. However the issue explicitly flags Fix 2 as 'important even if fix 1 lands', and it is still unfixed: orchestrator.py `_run_single_model` (:3136-3138) and `_process_lf_tiff` (:3814-3816) silently `return`/`continue` on a None predictor while their wrappers report `(filename, True, \"\")` — false success with zero output. To fully close: (a) make `_run_single_model` raise (or return a failure flag) when borrow returns None so `_process_lf_file` reports `(name, False, ...)`; (b) apply the same to `_process_lf_tiff`; (c) have run_preprocessing actually raise/surface when lf_failed is non-empty or the model pool is empty, instead of only logger.warning. preload_lf_models could also raise when ALL pools are empty rather than returning an empty dict.
- **#245** — Example CSV hardcoded lf_*_channel_index break for channel_count != 3 + string typo "Label Free" vs "Label-Free" silently corrupts cyto segmentation
  - Resolving PR(s): #204 fix(segmentation): LF composite pairing and ROI channel
  - Remaining gap: Two of the three proposed fixes are landed in code: (A) lf_*_channel_index auto-derived from channel_count with empty defaults, and (B) case/whitespace-insensitive Label-Free/Label Free comparison plus independent cyto-index derivation. Classified "partial" only because fix #1 — regenerating the shared example CSV on \\allen\aics\lumenoid\bfs_models\configs_example_20xLabelfree\ with a generic default and the typo corrected — is an artifact on a network share outside this repo and cannot be done/verified here. Note also: even with empty-string defaults, a *user-copied* old CSV that still carries hardcoded lf_nuclei_channel_index=3 will keep those values (params are only overwritten by the orchestrator when label-free prediction actually runs in that session); the robust path is the share-CSV regeneration, which remains open. PR #204 added the Bug-B normalization; the empty lf_* defaults date to the _default_params.py creation in #207.

**❌ Not addressed (7)** — no fix found in local code; needs new work:

- **#234** — Streamlit preprocessing UI drops `label_free_model_dir` from PreprocessRequest; orchestrator then reports `success` for a stage that was silently skipped
- **#235** — CuPy runtime errors abort segmentation in `upsample_masks` and `compute_overlap_matrix_gpu` — `except ImportError` is too narrow
- **#236** — GPU support is incomplete: cupy-cuda12x installed but nvidia-*-cu12 runtime wheels are not, so CuPy ops fail with "Failed to auto-detect CUDA root directory" on machines without CUDA Toolkit
- **#238** — Empty seg_model_nuc/seg_model_cyto raises ValueError despite CSV description promising "empty = built-in" fallback
- **#239** — `run_segmentation_pipeline` hardcodes `channel_idx = 0` regardless of the `channel` argument passed in
- **#241** — Segmentation re-validates Cellpose model paths on every per-timepoint call; identical config errors raised 97× per scene instead of failing fast once
- **#242** — No working Stop control during preprocessing; closing the GUI leaves the entire launcher chain alive

**❓ Insufficient info (1)** — cannot verify without more detail from the reporter:

- **#243** — Some path fields only accept Windows-style paths (C:\...); forward-slash equivalents (C:/..., /mnt/c/...) fail

## Per-issue detail

### #7 — ✅ Resolved

**Title:** CP3 Runner filename glob *_C0_T<num>.tif rejects single-channel OME-TIFFs

**Resolving PR(s):** #282 feat: add folder-of-TIFs input support with layout detection and voxel-size discovery

**Affected files:** `bfs2/preprocessing/denoise_cp3_runner.py`, `tests/test_preprocessing/test_denoise_cp3_runner_glob.py`

**Investigator finding (confidence: high):**

> denoise_cp3_runner.py:1478-1491 strict glob `pattern = f\"*_C{ch}_T*.tif\"` now falls back to
> `fallback = \"*_T*.tif\"` when zero matches, logging \"Strict glob ... matched 0 files; falling back
> to '*_T*.tif'\". Same fallback mirrored in the parallel-worker path at lines 1551-1564. Timepoint
> regex made OME-aware at lines 1499 & 1569: `re.search(r\"_T(\\d+)\\.(?:ome\\.)?tiff?$\",
> tiff_file.name, flags=re.IGNORECASE)` — matches both `_T0017.tif` and the issue's `_T0017.ome.tif`.
> Zero-work path now hard-fails instead of exit-0: lines 2082-2090 `if total_tasks == 0: print(\"[CP3
> Runner] ERROR: no input files were discovered...\"); sys.exit(2)` with comment explicitly citing
> \"(issue #7: `Completed 0/0 tasks across 1 scene(s)` with no output)\". Resolving commit 0845bef1
> (#282) diff adds exactly these lines.

**Notes / remaining gap:**

All three remedies from the issue's "Possible Solution" are present: (1) permissive `*_T*.tif`
fallback in both discovery paths, (2) OME-TIFF `_T<num>.ome.tif` timepoint parsing, (3) non-zero
exit (sys.exit(2)) with actionable message on zero discovered files. Implementation took the "at
minimum, permissive filename pattern" route rather than full bioio metadata discovery, which is
exactly what the issue offered as the minimum acceptable fix — defect (zero output / silent success
on single-channel OME-TIFFs) is gone.

**Adversarial verification — confirmed: True** (final status: ✅ Resolved)

> Independently re-confirmed all three fixes in the active runner
> bfs2/preprocessing/denoise_cp3_runner.py (the one invoked by denoise.py:841 and
> denoise_parallel.py:306). (1) Permissive fallback glob: lines 1478-1491 (serial
> _iter_timepoints_tiff_dir) and 1551-1564 (parallel _iter_timepoints_tiff_dir_paths) — strict
> `*_C{ch}_T*.tif` falls back to `*_T*.tif` on zero matches. I empirically tested in Python that
> `*_T*.tif` matches the issue's exact filename `3500008299_..._T017.ome.tif` (strict matched 0,
> fallback matched 2). (2) OME-aware timepoint regex `_T(\d+)\.(?:ome\.)?tiff?$` at lines 1499 and
> 1569 — tested, extracts '017' from `_T017.ome.tif`. (3) Zero-work hard-fail at lines 2082-2090: `if
> total_tasks == 0: ... sys.exit(2)` with comment explicitly citing issue #7. Routing confirmed:
> directory-of-TIFFs input (the issue scenario) hits the fallback-capable iterators in both serial
> (line 2209) and parallel (line 2031) paths; single-file path uses metadata-aware BioImage. git blame
> confirms all lines originate from commit 0845bef1 (#282) and remain on main.

_Residual risk:_

The `*_T*.tif` fallback is channel-agnostic: a genuine multi-channel folder whose filenames lack
`_C{ch}_` segments would pull all channels under one channel index. This does not affect the issue's
single-channel OME-TIFF scenario (correct behavior there) and is not a regression of the reported
bug. The hard-fail/regex/fallback are all single-sourced (no duplicate divergent path missing the
fix).

**Runtime test still warranted before closing?** No

Fix is verifiable by static reading: the issue's sample filenames (experiment_T017.ome.tif) match
the new fallback glob `*_T*.tif` and the OME-aware timepoint regex, and the zero-task exit path now
returns non-zero. A dedicated unit test (test_denoise_cp3_runner_glob.py) already exercises this. No
GPU/CP3 env needed to confirm the discovery logic.

---

### #8 — 🟡 Partial

**Title:** Headless CLI has multiple dead-ends for OME-TIFF inputs; _source_to_folder has no entry for AttenuationCorrected

**Resolving PR(s):** #282 feat: add folder-of-TIFs input support with layout detection and voxel-size discovery

**Affected files:** `bfs2/cli.py`, `bfs2/cli_parity.py`, `bfs2/preprocessing/orchestrator.py`, `tests/test_cli_source_to_folder.py`, `tests/test_cli_parity_direct_mode.py`

**Investigator finding (confidence: high):**

> The headline defect (no AttenuationCorrected entry / empty-string mapping) is fixed.
> bfs2/cli.py:2438-2444 — `target_folder = _source_to_folder.get(input_source, "")` followed by a
> literal-folder-name fallback: `if (preproc_dir / input_source).is_dir() or (preproc_dir /
> f"{input_source}_Crop").is_dir(): target_folder = input_source`. New entries `"Raw + Attenuation
> Corrected": "Raw_AttenuationCorrected"` etc. added at cli.py:2424-2425. Test
> tests/test_cli_source_to_folder.py:127-151 (`test_source_to_folder_literal_folder_name_fallback`)
> explicitly cites "Issue #8" and asserts `seg_nuclei_input_source=AttenuationCorrected` resolves.
> Other cited CLI dead-ends also fixed in cli_parity.py with comments naming the issue's defect
> numbers: escape hatch #8b at cli_parity.py:586-599 (`if params_csv and input_path and
> Path(input_path).is_dir() and any(... rglob("*_C*_T*.tif")): ... _run_direct_cli(...)`); channel-0
> cast #8c at cli_parity.py:577 & 615 (`if channel is None or (isinstance(channel, str) and channel ==
> ""):`) and `_apply_channel(cls, params, channel: str | int | None)` doing `str(channel).strip()` at
> cli_parity.py:268-272; direct-mode seg_nuclei_* default injection #8d at cli_parity.py:652-655.
> Per-file batch OME-TIFF handling: orchestrator.py:967-971 now coerces a single-file input to its
> parent dir and stages it (`tiff_path = Path(file_path); if tiff_path.is_file(): tiff_path =
> tiff_path.parent`).
> REMAINING GAP: the direct single-file preprocess entry still rejects an individual OME-TIFF.
> bfs2/preprocessing/orchestrator.py:139-153 `is_raw_format` returns only `suffix in [".nd2", ".czi",
> ".zarr"]` (no .tif/.ome.tif), and orchestrator.py:833-837 still raises `ValueError(f"Unsupported
> input type: {input_path}. Expected CSV file, raw format (ND2/CZI/OME-ZARR), or TIFF directory.")` —
> the issue's explicit request to accept individual OME-TIFFs (and fix the error message that omits
> OME-TIFF) is not addressed for the standalone preprocess path.

**Notes / remaining gap:**

PR #282 resolved the headline defect (_source_to_folder / AttenuationCorrected) plus
segment-subcommand defects #6, #7/#8b, #8/#8c, #9/#8d, and the batch/run per-file OME-TIFF dead-end
(#1/#3), with a test explicitly referencing Issue #8. The user's stated "Expected Behavior" (at
least one invocation runs segmentation on preprocessed/AttenuationCorrected/) is now achievable.
Marked partial only because one sub-request remains unaddressed: the standalone `bfs2-cli preprocess
--input_path <single.ome.tif>` entry still raises "Unsupported input type" (is_raw_format excludes
.tif/.ome.tif at orchestrator.py:139-153; else-branch at 833-837), and the error message still omits
OME-TIFF. To fully close: either add .tif/.ome.tif handling to the single-file preprocess entry, or
update the error text. Note: PR #282 is this repo's own numbering; AllenCell issue #8 numbering is
unrelated.

**Adversarial verification — confirmed: True** (final status: 🟡 Partial)

> Independently re-verified every code path the issue covers; the investigator's "partial" assessment
> is accurate.
>
> CONFIRMED FIXES:
> - _source_to_folder AttenuationCorrected gap (issue #6 / pain point cli.py:2004-2017): new keys "Raw
> + Attenuation Corrected": "Raw_AttenuationCorrected" and "...Denoised" at bfs2/cli.py:2424-2425,
> PLUS a literal-folder-name fallback at cli.py:2438-2444 (`target_folder =
> _source_to_folder.get(input_source, ""); if not target_folder: if (preproc_dir /
> input_source).is_dir() or (preproc_dir / f"{input_source}_Crop").is_dir(): target_folder =
> input_source`). Test test_source_to_folder_literal_folder_name_fallback at
> tests/test_cli_source_to_folder.py:127 covers it.
> - Channel-0 cast (#8, pain point cli_parity.py:511-518): segment() signature `channel: str = ""` at
> cli_parity.py:553; guards at cli_parity.py:577 and 615 use `if channel is None or
> str(channel).strip() == ""` (not `if not channel`), and _apply_channel at cli_parity.py:268-272 does
> `str(channel).strip()`. Fire's "0"→int 0 is now preserved.
> - Escape hatch (#7, pain point cli_parity.py:519-528): cli_parity.py:590-599 — when both
> --input_path and --params_csv given and the dir contains `*_C*_T*.tif`, routes to _run_direct_cli
> bypassing the rigid resolver.
> - Direct-mode seg_nuclei_* default injection (#9, pain point cli.py:2086): cli_parity.py:652-655
> sets seg_nuclei_flow_threshold/cellprob_threshold/min_size/stitch_threshold so cli.py:2276
> require_param no longer trips.
> - Per-file batch OME-TIFF (#1/#3): orchestrator.py:969-971 coerces a single-file input to its parent
> dir, then stages it to canonical layout (orchestrator.py:982-1029). The row-by-row "Unsupported
> input type" dead-end is resolved for the batch path.
>
> CONFIRMED RESIDUAL GAP (why partial, not resolved): the standalone single-file preprocess path still
> rejects an individual OME-TIFF exactly as the issue describes. `is_raw_format` at
> bfs2/preprocessing/orchestrator.py:153 still returns only `suffix in [".nd2", ".czi", ".zarr"]` (no
> .tif/.ome.tif). For `bfs2-cli preprocess --input_path file.ome.tif` (no params_csv),
> cli_parity.py:540 calls _run_direct_cli → cli.py:2346 builds the request with
> `_coerce_input_path(input_path)`, which (cli.py:159-170) returns `Path(input_path)` UNCHANGED — it
> does NOT coerce a single file to its parent. The orchestrator dispatch (orchestrator.py:791/812/833)
> then misses is_raw_format and is_dir() and raises `ValueError(f"Unsupported input type:
> {input_path}. Expected CSV file, raw format (ND2/CZI/OME-ZARR), or TIFF directory.")` at
> orchestrator.py:834-836 — the error message still omits OME-TIFF, exactly the issue's complaint. The
> issue's explicit "Possible Solution" ("the preprocessor should accept individual OME-TIFFs") is not
> implemented for the standalone path.

_Residual risk:_

Standalone `bfs2-cli preprocess --input_path <single>.ome.tif` (and `segment` direct mode on a
single file) still fails with "Unsupported input type ... Expected ... ND2/CZI/OME-ZARR, or TIFF
directory", which omits OME-TIFF. Workaround is to pass the parent directory. is_raw_format
(orchestrator.py:153) and the error message (orchestrator.py:834-836) need .tif/.ome.tif acceptance,
OR _coerce_input_path should coerce a single TIFF file to its parent. The batch/params-csv paths are
fine; only the direct single-file entry remains broken.

**Runtime test still warranted before closing?** No

Fixes are verifiable by static reading and are covered by dedicated unit tests
(test_cli_source_to_folder.py citing Issue #8, test_cli_parity_direct_mode.py). The remaining gap is
also confirmed by static reading of is_raw_format and the orchestrator else-branch.

---

### #234 — ❌ Not addressed

**Title:** Streamlit preprocessing UI drops `label_free_model_dir` from PreprocessRequest; orchestrator then reports `success` for a stage that was silently skipped

**Resolving PR(s):** —

**Affected files:** `bfs2/ui/streamlit_app/pages/preprocessing.py`, `bfs2/ui/streamlit_app/actions/pipeline_actions.py`, `bfs2/types/requests.py`, `bfs2/preprocessing/orchestrator.py`, `bfs2/api.py`

**Investigator finding (confidence: high):**

> Bug A STILL PRESENT. preprocessing.py:2752-2754 constructs PreprocessRequest with only
> `label_free_enabled=get_param(params, "label_free_enabled", False)`,
> `label_free_backend=get_param(params, "label_free_backend", "pytorch")`,
> `label_free_model_variant=get_param(params, "lf_model_variant", "")` — NO `label_free_model_dir=`
> line. `grep -rn "label_free_model_dir=" bfs2/ui/` returns nothing, confirming the UI never passes
> it. The request default is unchanged: requests.py:156 `label_free_model_dir: str =
> "models/labelfree"`. Downstream is correctly wired (api.py:359
> `label_free_model_dir=request.label_free_model_dir`), so the user-configured CSV path is silently
> dropped exactly as described. A second UI constructor pipeline_actions.py:142 omits ALL label_free_*
> fields too. git log -S"label_free_model_dir" -- preprocessing.py shows only the original feature
> commit #85; no fix commit added the missing line. Bug B STILL PRESENT. orchestrator.py:2475-2481
> returns `{"output_dir":..., "stages_run": stages_run, ..., "success": True, ...}` unconditionally —
> no comparison of stages_run against the set of enabled stages, so an enabled-but-skipped LF stage
> still yields success=True. (Sibling sequential path at 2535 returns `success=len(all_outputs)>0`,
> but the batch path at 2479 has no such guard.)

**Notes / remaining gap:**

Neither bug is fixed. Bug A fix: add `label_free_model_dir=get_param(params, "label_free_model_dir",
"models/labelfree"),` to the PreprocessRequest at preprocessing.py:2752-2754 (insert between
label_free_backend and label_free_model_variant). Also add the LF fields
(label_free_enabled/backend/model_dir/model_variant) to the pipeline_actions.py:142 constructor,
which currently omits them entirely. Bug B fix: at the batch-path return
(orchestrator.py:2475-2481), compare stages_run to the enabled stages and raise or set success=False
/ emit a loud warning if an enabled stage (notably label_free_prediction) did not run; the
sequential path already gates on len(all_outputs)>0 at line 2535 but the batch path does not.

**Runtime test still warranted before closing?** No

Defect is verifiable by static inspection: the PreprocessRequest constructor literally lacks the
label_free_model_dir keyword argument, and the orchestrator return hardcodes success=True. No
runtime needed to confirm absence of the fix.

---

### #235 — ❌ Not addressed

**Title:** CuPy runtime errors abort segmentation in `upsample_masks` and `compute_overlap_matrix_gpu` — `except ImportError` is too narrow

**Resolving PR(s):** —

**Affected files:** `bfs2/segmentation/orchestrator.py`

**Investigator finding (confidence: high):**

> Both defects are still present verbatim in current main.
>
> (1) upsample_masks — orchestrator.py:894-909:
> ```
>     try:
>         from bfs2.utils.xp import HAS_CUPY
>         if HAS_CUPY:
>             import cupy as cp
>             masks_gpu = cp.asarray(masks)   # RuntimeError raised here on broken CUDA
>             ...
>             return result
>     except ImportError:
>         pass
> ```
> Line 908 is still the narrow `except ImportError:` — a RuntimeError ("Failed to auto-detect CUDA
> root directory") propagates and the CPU fallback at line 912 is unreachable.
>
> (2) compute_overlap_matrix_gpu — orchestrator.py:948-1001: the only try/except (lines 948-953) wraps
> just the `from bfs2.utils.xp import HAS_CUPY` import to set `gpu_available`. The actual GPU work
> (lines 957-1001) — `nuc_gpu = cp.asarray(nuclei_masks)` at line 963, etc. — has NO surrounding
> try/except at all, and there is no runtime-error→CPU fallback (the CPU branch at line 1003 is an
> `else`, only taken when gpu_available is False). A RuntimeError from cp.asarray propagates
> unguarded.
>
> Git history confirms no fix: `git log -S"except ImportError" -- bfs2/segmentation/orchestrator.py`
> and `git log -L 894,909:...` show line 908's `except ImportError: pass` was last touched by PR #92
> (a README/docs commit) and PR-introduced by #92's GPU-upsample addition; never broadened. No commit
> since 2026-04 mentions broadening the except / runtime CUDA fallback for these helpers. The
> CUDA-related commits found (#379, #197, #198, #298, #284, #272) all concern the features/CP-measure
> GPU path or CuPy cache dirs, not segmentation orchestrator upsample/overlap.

**Notes / remaining gap:**

Defect is fully unfixed. To resolve: 1. upsample_masks (orchestrator.py:908): broaden `except
ImportError:` to `except Exception as _e:` with a `logger.warning(f"GPU upsample failed
({type(_e).__name__}: {_e}), falling back to CPU")`, falling through to the existing CPU branch at
line 912. 2. compute_overlap_matrix_gpu (orchestrator.py:957-1001): the GPU block currently has no
runtime guard. Wrap the GPU fast-path in try/except so a RuntimeError logs a warning and falls back
to the CPU branch (lines 1006-1025). Currently the CPU code is an `else` of `gpu_available`, so it
would need restructuring (e.g. set a flag / extract the CPU path into a reusable block, or re-run
with gpu_available=False on exception). 3. Per the issue's last note, audit other CuPy fast-paths in
the codebase for the same narrow-except trap (e.g. via `grep -rn "except ImportError" bfs2/` near
`cp.asarray`). The issue also references a related install-side problem (missing nvidia-*-cu12
wheels) — out of scope for this orchestrator code fix.

**Runtime test still warranted before closing?** No

Static inspection of the two functions definitively shows the narrow/absent exception handling the
issue describes; no runtime reproduction needed to confirm the defect is unfixed. Reproducing would
require a machine with cupy installed but CUDA runtime unreachable, which is not available here.

---

### #236 — ❌ Not addressed

**Title:** GPU support is incomplete: cupy-cuda12x installed but nvidia-*-cu12 runtime wheels are not, so CuPy ops fail with "Failed to auto-detect CUDA root directory" on machines without CUDA Toolkit

**Resolving PR(s):** —

**Affected files:** `pyproject.toml`, `install/requirements/requirements-gpu.txt`, `install/requirements/locked/py313-windows.txt`, `install/requirements/locked/py314-windows.txt`, `install/bfs2_installer.py`, `bfs2/utils/xp.py`

**Investigator finding (confidence: high):**

> Issue's core defect: the GPU install ships cupy + torch but NOT the standalone nvidia-* CUDA runtime
> wheels (cublas, cufft, curand, cusolver, cusparse, cuda-runtime, cuda-nvrtc, nvjitlink) that CuPy
> needs to self-locate libs without a system CUDA Toolkit. This repo moved to cu13 but the defect
> class is identical and STILL PRESENT on the Windows install surface.
>
> pyproject.toml:123-129 `gpu` extra contains ONLY: `cupy-cuda13x>=14.0.1,<15`,
> `cuda-pathfinder>=1.5`, `torch==2.12.0`, `torchvision==0.27.0`, `nvidia-nvcomp-cu13>=5.1` — no
> nvidia-cublas/cufft/curand/cusolver/cusparse/cuda-runtime/cuda-nvrtc/nvjitlink. Same for `gpu-cu130`
> at :138-144. Grep for those runtime wheels in pyproject.toml returns NONE.
>
> install/requirements/requirements-gpu.txt:11-15 lists only `cupy-cuda13x` and `nvidia-nvcomp-cu13`.
>
> install/requirements/locked/py313-windows.txt — the actual Windows install surface — contains only
> `cupy-cuda13x==14.1.1` (:124), `nvidia-libnvcomp-cu13==5.2.0.13` (:443),
> `nvidia-nvcomp-cu13==5.2.0.13` (:445), `torch==2.12.0+cu132` (:758). `grep -ci nvidia-` = 3 lines
> (only nvcomp). The CUDA runtime wheels are absent (grep for nvidia-cublas/cufft/etc returns NONE for
> both py313/py314-windows.txt). Same for py314-windows.txt.
>
> Contrast: py313-linux.txt:441-481 DOES contain nvidia-cublas==13.4.0.1,
> nvidia-cuda-runtime==13.2.75, nvidia-cuda-nvrtc==13.2.78, nvidia-cufft, nvidia-curand,
> nvidia-cusolver, nvidia-cusparse, nvidia-nvjitlink — but these are pulled transitively by the LINUX
> torch+cu13 wheel, not by an explicit GPU-extra entry. On Windows, torch's CUDA libs are bundled
> inside the torch wheel and do not satisfy CuPy's separate runtime discovery, so Windows installs
> (the issue's scenario) have zero CuPy-usable runtime wheels.
>
> install/bfs2_installer.py:1200-1235 installs base_requirements (the gpu extra) + torch from the
> cu132/cu130 index; there is NO post-step pip-installing the nvidia-* runtime wheels (issue solution
> #2). bfs2/utils/xp.py:76-94 `_ensure_cuda_path_for_wsl` only sets CUDA_PATH on WSL to dodge a
> DIFFERENT cupy 14.x bug ('LoadedDL' has no 'found_via'); there is no startup `cp.asarray([1])` probe
> / global non-CuPy fallback (issue solution #3) — xp.py:96-113 just catches import failure.
> docs/installation.md:436 still only says "Ensure CUDA_PATH environment variable is set" — does not
> document installing the nvidia-* wheels.
>
> git log -300 and --since=2026-01-01 on the windows locked file show only sync-deps chores and
> cupy-fork/lockfile-generation commits — no commit adding nvidia CUDA runtime wheels to the GPU
> extras/installer.

**Notes / remaining gap:**

Not addressed for Windows. Fix per issue solution #1: add the cu13 runtime wheels
(nvidia-cuda-runtime-cu13, nvidia-cuda-nvrtc-cu13, nvidia-cublas-cu13, nvidia-cufft-cu13,
nvidia-curand-cu13, nvidia-cusolver-cu13, nvidia-cusparse-cu13, nvidia-nvjitlink-cu13) to the `gpu`
and `gpu-cu130` extras in pyproject.toml:123-144, re-run scripts/sync_deps.py to regenerate the
locked Windows files (py313/py314-windows.txt), so the standalone Windows installer pulls them.
Optionally add a startup `cp.asarray([1])` self-check in bfs2/utils/xp.py that flips
HAS_CUPY/backend to CPU globally if it fails (issue solution #3) and document the requirement in
docs/installation.md. Note the issue text references cu12/v2.8.6; this repo is now cu13, so the
exact package names shift to the -cu13 suffix, but the missing-runtime-wheels defect is unchanged on
Windows. Linux is fine (runtime wheels arrive transitively via the Linux torch wheel).

**Runtime test still warranted before closing?** Yes

Definitive confirmation requires a fresh Windows GPU install with NVIDIA driver but no CUDA Toolkit
/ no CUDA_PATH, then `cp.asarray([1,2,3])` — the issue's exact repro. Static inspection strongly
shows the Windows install surface lacks the runtime wheels, but whether torch's bundled libs happen
to satisfy CuPy on a given Windows box can only be settled at runtime on Windows (this audit ran on
Linux/WSL).

---

### #237 — 🟡 Partial

**Title:** Standalone installer doesn't install [label-free] extras; label-free silently completes with zero output and the GUI reports success

**Resolving PR(s):** 1c234566 fix(installer,labelfree,ui): add label-free deps to all installers; fix CR issues

**Affected files:** `install/bfs2_installer.py`, `install/install.sh`, `install/install.ps1`, `pyproject.toml`, `bfs2/preprocessing/label_free_prediction.py`, `bfs2/preprocessing/orchestrator.py`

**Investigator finding (confidence: high):**

> FIX 1 (installer extras) — RESOLVED. install/bfs2_installer.py:54 `BASE_INSTALL_EXTRAS =
> [\"label-free\", \"logging\", \"features\", \"analytics\"]`; used at :1173 `extras =
> list(BASE_INSTALL_EXTRAS)` → :1181 `pkg_spec = f\".[{','.join(extras)}]\"`, so the standalone
> installer always installs `[label-free]`. install/install.sh:499 `EXTRAS=\"label-free\"`,
> install/install.ps1:780 `$extras = @(\"label-free\")`. pyproject.toml:180-183 still defines
> hydra-core/omegaconf/monai; lockfiles compiled with `--extra label-free`
> (install/requirements/requirements.txt:225,338,508). Commit 1c234566 message: \"include `label-free`
> extra so omegaconf/hydra-core/monai are installed (root cause of 'No module named
> omegaconf')\".\n\nPOOL DIAGNOSTIC — improved (part of same PR). label_free_prediction.py:992-1001
> detects an empty pool, `del`s the model, and logs an actionable error naming the missing
> `label-free` extra. But preload_lf_models does NOT raise — it returns a (possibly emptied)
> pool.\n\nFIX 2 (silent success when pool empty) — NOT addressed in 2 of 3 LF paths.
> orchestrator.py:3132 `_run_single_model`: lines 3136-3138 `if predictor is None: logger.error(...);
> return` — swallowed; outer `_process_lf_file` then returns `(bf_tiff.name, True, \"\")` at :3179 =
> false success (exactly the issue's quoted defect). Second path orchestrator.py:3814-3816 `if
> predictor is None: continue` → returns `(name, True, \"\")` at :3840 = false success. Only the batch
> path orchestrator.py:2306-2307 `if predictor is None: raise RuntimeError(...)` correctly yields
> `(name, False, err)` at :2350. Even there, lf_failed only triggers `logger.warning` (:2376-2379,
> :3205-3208) — the orchestrator never raises/fails the run on LF failures.

**Notes / remaining gap:**

The installer half of the issue (Fix 1) is fully resolved by PR 1c234566, plus the pool-empty error
message now names the missing extra. In practice a fresh standalone install will no longer hit the
missing-omegaconf scenario. However the issue explicitly flags Fix 2 as 'important even if fix 1
lands', and it is still unfixed: orchestrator.py `_run_single_model` (:3136-3138) and
`_process_lf_tiff` (:3814-3816) silently `return`/`continue` on a None predictor while their
wrappers report `(filename, True, \"\")` — false success with zero output. To fully close: (a) make
`_run_single_model` raise (or return a failure flag) when borrow returns None so `_process_lf_file`
reports `(name, False, ...)`; (b) apply the same to `_process_lf_tiff`; (c) have run_preprocessing
actually raise/surface when lf_failed is non-empty or the model pool is empty, instead of only
logger.warning. preload_lf_models could also raise when ALL pools are empty rather than returning an
empty dict.

**Adversarial verification — confirmed: True** (final status: 🟡 Partial)

> Independently re-confirmed both halves. FIX 1 (installer extras) RESOLVED:
> install/bfs2_installer.py:54 BASE_INSTALL_EXTRAS=["label-free",...] used at :1173/:1181
> (pkg_spec=".[label-free,...]"); install/install.sh:499 EXTRAS="label-free"; install/install.ps1:780
> $extras=@("label-free"). Fresh installs now pull omegaconf/hydra-core/monai, killing the "No module
> named omegaconf" root cause. FIX 2 (silent success on empty pool) STILL BROKEN in 2 of 3 live LF
> paths. Verified three distinct reachable functions each have their own LF block: (a)
> _process_csv_batch -> _process_lf_file_batch at orchestrator.py:2306-2307 RAISES on predictor is
> None -> returns (name,False,err) at :2350 (correct); (b) _process_single_raw_file ->
> _run_single_model at orchestrator.py:3136-3138 `if predictor is None: logger.error(...); return` --
> serial caller (:3176-3177) ignores the None return and falls through to `return (bf_tiff.name, True,
> "")` at :3179 = FALSE SUCCESS, exactly the issue defect; (c) _process_tiff_directory ->
> _process_lf_tiff at orchestrator.py:3815-3816 `if predictor is None: continue` then `return
> (bf_tiff.name, True, "")` at :3840 = FALSE SUCCESS (zero TIFFs written). The issue's Expected
> Behavior ("orchestrator raises loudly when pool empty") is met in NO path: lf_failed only triggers
> logger.warning (:2376-2379, :3205-3208); preload_lf_models (label_free_prediction.py:992-1005)
> deletes empty pools and returns without raising. Pool diagnostic message (:995-1000) names the
> missing label-free extra (improved) but does not raise.

_Residual risk:_

A user running preprocessing via the _process_single_raw_file or _process_tiff_directory paths (not
the atomic batch path) whose LF model pool is empty for any reason other than the now-fixed
installer (e.g. corrupt checkpoint, missing config.yaml, OOM during build, a non-installer venv
missing label-free) still gets green-success with zero LabelFree/ output and no run failure. The
installer fix masks the most common trigger but the underlying silent-success logic remains in 2 of
3 paths, and the orchestrator never fails the run on LF failure in any path.

**Runtime test still warranted before closing?** No

Both defects are statically determinable from source. Fix 1 presence is provable by reading the
installer extras list; the remaining Fix 2 silent-return is a plain code path (predictor is None →
return → True) requiring no execution to confirm.

---

### #238 — ❌ Not addressed

**Title:** Empty seg_model_nuc/seg_model_cyto raises ValueError despite CSV description promising "empty = built-in" fallback

**Resolving PR(s):** —

**Affected files:** `bfs2/segmentation/orchestrator.py`, `bfs2/config/processing_parameters.csv`, `bfs2/config/_default_params.py`

**Investigator finding (confidence: high):**

> The defect is present verbatim in the current core path. orchestrator.py:1750-1751 reads
> `nuclei_model = params.get("seg_model_nuc", "")` / `cyto_model = params.get("seg_model_cyto", "")`
> (no `or "cpsam"` fallback). orchestrator.py:2284-2287 then raises exactly as the issue quotes: `if
> run_nuclei and not nuclei_model: raise ValueError("nuclei_model path required for nuclei
> segmentation")` and the cyto equivalent. This raise sits BEFORE the model-object check at 2302 (`if
> nuclei_cp_model is None and cyto_cp_model is None`), so it fires even when a preloaded model object
> is passed in. The docs still promise the missing fallback: processing_parameters.csv:33
> `seg_model_nuc,,segment,...(empty = built-in 'cpsam')` and _default_params.py:1093 `...(empty =
> built-in 'nuclei')` (note the two doc sources even disagree, nuclei vs cpsam — no reconciliation
> occurred). `git log -S"path required for nuclei segmentation"` shows the string only in the original
> add commit 93e74412; `git log -S"falling back to built-in"` returns nothing — the issue's proposed
> warning-fallback patch was never applied. The batch wrappers DO default (`run_segmentation_batch`
> line 4179 and `segment_batch_from_csv` line 5066: `... .strip() or "cpsam"`), but those local values
> are not written back into `temp_params` (4360 `temp_params = params.copy()` with no seg_model_*
> override), so the per-timepoint `run_segmentation` call still re-reads the empty string and raises.

**Notes / remaining gap:**

To fix per the issue, pick one of the two reconciliations. Code-aligns-to-docs (issue's preferred
minimal patch): at orchestrator.py:2284-2287 replace the raises with fallbacks — `if run_nuclei and
not nuclei_model: nuclei_model = "nuclei"; logger.warning(...)` and `if run_cyto and not cyto_model:
cyto_model = "cpsam"; logger.warning(...)` (the issue notes `_resolve_model_path` at
orchestrator.py:146 already accepts bare names). Also reconcile the contradictory doc strings:
processing_parameters.csv:33 says nuclei→'cpsam' while _default_params.py:1093 says nuclei→'nuclei'.
Alternatively, align docs-to-code: mark the field required, update both CSV/_default_params
descriptions, and have the UI segmentation page block empty submission with a 'cpsam' default. Add a
unit test for the empty-value path of run_segmentation.

**Runtime test still warranted before closing?** No

Static read is conclusive: the exact raising lines (2284-2287) and the empty-default param reads
(1750-1751) remain unchanged, no fallback/warning was added, and the CSV docs still promise the
absent behavior. No runtime needed to confirm the defect persists.

---

### #239 — ❌ Not addressed

**Title:** `run_segmentation_pipeline` hardcodes `channel_idx = 0` regardless of the `channel` argument passed in

**Resolving PR(s):** —

**Affected files:** `bfs2/segmentation/orchestrator.py`

**Investigator finding (confidence: high):**

> orchestrator.py:5263-5264 still reads `# Determine channel index from channel name` then
> `channel_idx = 0` (hardcoded). The `channel: str` arg (orchestrator.py:5165) is never parsed into an
> int; `channel_idx` is passed straight to run_segmentation as `nuclei_channel=channel_idx`
> (orchestrator.py:5283). grep for `re.fullmatch`/`int(channel`/`channel.strip`/`lstrip` in the file
> returns nothing — no parse logic exists. git log -S"channel_idx" on this path shows only old PR #42
> (10ba424d), which predates and did not fix this. The issue's suggested fix (regex parse of the
> channel string) has not been applied.

**Notes / remaining gap:**

Still needs fixing: parse the integer out of the `channel` string at orchestrator.py:5264, e.g. `m =
re.fullmatch(r"[Cc]?(\d+)", channel.strip() if channel else ""); channel_idx = int(m.group(1)) if m
else 0`, before passing it as `nuclei_channel`. Currently masked because callers pass
`nuclei_input_override`, but the channel-glob path silently uses C0 for any caller that omits the
override.

**Runtime test still warranted before closing?** No

Pure static defect — a hardcoded literal that is plainly visible in source. No runtime needed to
confirm `channel_idx = 0` ignores the `channel` argument.

---

### #240 — ✅ Resolved

**Title:** seg_skip_if_exists=True is ignored when segmentation runs via the GUI's per-timepoint loop

**Resolving PR(s):** f0ccb33b fix(segmentation,features): dual-GPU parallel processing, thread safety, log restructuring (no PR# in subject; added the per-file skip in segment.py discovery loop)

**Affected files:** `bfs2/ui/streamlit_app/pages/segment.py`, `bfs2/api.py`, `bfs2/segmentation/orchestrator.py`

**Investigator finding (confidence: med):**

> The user-facing defect (GUI re-segments timepoints whose masks already exist) is fixed in the GUI
> dispatch layer, not in the orchestrator path the issue's "Possible Solution" named. In
> bfs2/ui/streamlit_app/pages/segment.py, the per-scene discovery loop reads the flag and pre-filters
> work items BEFORE any per-timepoint orchestrator call: segment.py:2606 `skip_existing =
> get_param(params, "seg_skip_if_exists", False)`; segment.py:3077-3078 collects existing masks `if
> skip_existing and scene_output_dir.exists(): existing_mask_stems = {f.stem.removesuffix("_cp_masks")
> for f in scene_output_dir.glob("*_cp_masks.tif*")}`; segment.py:3127-3129 short-circuits `if
> existing_mask_stems and nuclei_input_file.stem in existing_mask_stems: _skipped_count += 1;
> continue` — so the file is never appended to `all_work_items` (3131) and never reaches
> `_process_single_file` → api.run_segmentation → run_segmentation_pipeline. This matches
> api.py:509-513's comment "the UI dispatches per-timepoint ... skip_if_exists filtering done
> upstream." Consistent with the issue's diagnosis, the orchestrator per-tp functions themselves still
> do NOT consult the flag: grep for `seg_skip_if_exists` in orchestrator.py only hits lines 4128-4144
> inside run_segmentation_batch; run_segmentation_pipeline (orchestrator.py:5162-5325) calls
> run_segmentation + save_segmentation_results unconditionally with no skip check, and api.py:763
> calls _run_segmentation unconditionally. But because the UI filters first, the user-facing redundant
> compute is eliminated.

**Notes / remaining gap:**

Current code implements the fix in the right place for GUI mode (segment.py work-item discovery), so
the redundant-compute symptom should be gone. Open risks: (1) the orchestrator-internal functions
run_segmentation_pipeline/run_segmentation still ignore seg_skip_if_exists, so any caller NOT going
through segment.py's discovery loop (e.g. a direct nuclei_input_override per-tp dispatch, or the
REST API) gets no skip — partial coverage relative to the issue's request to fix it inside
run_segmentation_pipeline. (2) The skip is a string-stem equality test; verify it survives
crop/nested-scene layouts where input stems may differ from mask stems. Since the same skip code
already existed in the reporter's v2.8.6 yet failed, a runtime repro is the only way to be sure the
matching now fires.

**Adversarial verification — confirmed: True** (final status: ✅ Resolved)

> Independently verified the GUI per-file skip is present and load-bearing.
> bfs2/ui/streamlit_app/pages/segment.py:2606 reads skip_existing = get_param(params,
> "seg_skip_if_exists", False); :3077-3078 builds existing_mask_stems =
> {f.stem.removesuffix("_cp_masks") for f in scene_output_dir.glob("*_cp_masks.tif*")}; :3127-3129
> short-circuits `if existing_mask_stems and nuclei_input_file.stem in existing_mask_stems:
> _skipped_count += 1; continue` so the file is never appended to all_work_items (:3131). The single
> GUI action run_segmentation_action (:2244) consumes only all_work_items in BOTH the parallel (:3178)
> and serial (:3211) dispatch — no alternate GUI path bypasses the filter. So the issue's user-facing
> reproduction (extend tp_range 1-49 to 1-97 with seg_skip_if_exists=True) no longer re-segments
> existing timepoints. Separately confirmed the issue's named orchestrator functions are NOT fixed:
> run_segmentation_pipeline (orchestrator.py:5162-5320) calls run_segmentation (:5279) +
> save_segmentation_results (:5293) unconditionally with no skip check, and api.py:763 calls
> _run_segmentation unconditionally; seg_skip_if_exists is consulted only in the batch path
> (orchestrator.py:4131, _filter_skip_if_exists at :3912). The defect is fixed at the GUI dispatch
> layer rather than in the orchestrator path the issue's Possible Solution proposed.

_Residual risk:_

(1) Stem-matching fragility: GUI matches raw nuclei_input_file.stem against the on-disk mask stem,
but save_segmentation_results re-derives the mask stem (orchestrator.py:3536-3548) and can re-append
a scene suffix _S{n} when the raw input stem lacks one. In the common layout (inputs already named
..._S0_C1_T####) they match, but in layouts where they diverge the skip silently fails and
re-segments — reproducing the issue's symptom. (2) No unit test covers the GUI per-file skip
(existing_mask_stems); tests only cover the CLI/batch _filter_skip_if_exists path
(tests/test_segmentation/test_skip_if_exists.py, tests/test_cli.py). (3) Non-GUI callers of
run_segmentation_pipeline / api.run_segmentation without upstream filtering remain vulnerable since
the orchestrator still ignores the flag.

**Runtime test still warranted before closing?** Yes

The reporter ran v2.8.6, which (per git merge-base) ALREADY contained the segment.py per-file skip
from f0ccb33b, yet still observed full re-segmentation. That discrepancy is unexplained by static
reading: the skip hinges on `nuclei_input_file.stem` exactly equaling the `{stem}_cp_masks` stem
stripped of suffix. If input stems and mask stems diverge (e.g. crop/scene-folder layout, or a
`.tiff` vs `.tif` mismatch, or per-tp dispatch via nuclei_input_override bypassing the discovery
loop's existing_mask_stems set), the skip silently no-ops. A live GUI run — segment tp 1-49, then
set tp 1-97 with seg_skip_if_exists=True and confirm T0001-T0049 are skipped (not re-run) — is
needed to confirm the stem-matching actually fires on a real nested/crop dataset.

---

### #241 — ❌ Not addressed

**Title:** Segmentation re-validates Cellpose model paths on every per-timepoint call; identical config errors raised 97× per scene instead of failing fast once

**Resolving PR(s):** —

**Affected files:** `bfs2/segmentation/orchestrator.py`, `bfs2/api.py`, `bfs2/ui/streamlit_app/pages/segment.py`

**Investigator finding (confidence: high):**

> Per-timepoint re-validation is still in place. The UI dispatch loop builds one work item per
> timepoint and calls _process_single_file → api.run_segmentation for each (segment.py:3176-3213
> Phase-2 loop; segment.py:2946 `result = run_segmentation(request, ...)` inside the per-file
> closure). Each call re-runs the full per-call path: api.run_segmentation logs "Starting
> segmentation: ..." (api.py:485-489) and "Found N images to process" (api.py:539), then the
> orchestrator's per-call run_segmentation re-raises the static-config error every time at
> orchestrator.py:2284-2285 `if run_nuclei and not nuclei_model: raise ValueError("nuclei_model path
> required for nuclei segmentation")` (and :2286-2287 for cyto). nuclei_model is read per-call at
> orchestrator.py:1750 `nuclei_model = params.get("seg_model_nuc", "")`. There is NO static-config
> validation pass before the per-timepoint loop: grep for validate_segmentation_config /
> validate_static_config / _validate_model_paths / fail-fast across bfs2/segmentation/, api.py,
> segment.py returns nothing. The only once-per-run step, preload_segmentation_models
> (segment.py:2767; orchestrator.py:5019), does NOT fail fast — it silently defaults an empty model to
> cpsam at orchestrator.py:5066 `nuclei_model = str(params.get("seg_model_nuc", "")).strip() or
> "cpsam"`, so it neither validates the empty-model case the issue describes nor aborts before the
> loop. git log since 2026-04-01 on the three implicated files shows no validation/fast-fail commit.

**Notes / remaining gap:**

Still needs: a single static-config validation pass at orchestrator entry / before the per-timepoint
dispatch (the issue suggests api.run_segmentation or the UI batch entry in segment.py before the
Phase-2 loop, after work-item discovery). It should validate once and abort: seg_run_nuclei +
seg_model_nuc (path exists / built-in name resolvable), seg_run_cyto + seg_model_cyto, input dir
exists and contains TIFFs, ROI channel index plausible, LF model dir/variant exist. Note a subtle
interaction: preload_segmentation_models coerces empty seg_model_nuc to "cpsam"
(orchestrator.py:5066) while the per-call orchestrator treats empty as a hard error
(orchestrator.py:2284) — so the empty-model repro in the issue both spams 97× AND is inconsistent
between the preload and per-call paths; the validation pass should reconcile this (decide whether
empty == cpsam or empty == error, in one place). The issue also flags that the per-timepoint
re-validation pattern likely affects other stages (tracking/features) — out of scope here but worth
a follow-up audit.

**Runtime test still warranted before closing?** No

Static code inspection is conclusive: the per-call raise at orchestrator.py:2284-2285 is reached
inside the per-timepoint loop with no preceding single-pass validation/abort, and no resolving
commit exists. No runtime reproduction needed to confirm the defect is unaddressed.

---

### #242 — ❌ Not addressed

**Title:** No working Stop control during preprocessing; closing the GUI leaves the entire launcher chain alive

**Resolving PR(s):** —

**Affected files:** `bfs2/preprocessing/orchestrator.py`, `bfs2/ui/streamlit_app/pages/preprocessing.py`, `bfs2/utils/stop_flag.py`, `bfs2/ui/streamlit_launcher.py`, `bfs2/cli_launcher.py`, `bfs2/segmentation/orchestrator.py`

**Investigator finding (confidence: high):**

> Bug A (no working Stop in preprocessing) — STILL PRESENT. The UI Stop button only writes the flag:
> bfs2/ui/streamlit_app/pages/preprocessing.py:2572-2576 `if st.button("Stop Processing", ...): from
> bfs2.utils.stop_flag import request_stop; request_stop(project_root)`. The preprocessing
> orchestrator NEVER consults it: `grep -rn
> "is_stop_requested|check_stop|StopChecker|StopProcessing|stop_flag" bfs2/preprocessing/` returns
> ZERO matches across the whole module (per-timepoint loop at orchestrator.py:374, CSV-batch loops,
> scene loops, label-free/denoise inner loops). The issue explicitly notes the infra exists
> (bfs2/utils/stop_flag.py:31-49 request_stop/clear_stop/is_stop_requested) "it just isn't consulted
> in the inner loops" — confirmed. For contrast, the SEGMENTATION orchestrator does poll it
> (bfs2/segmentation/orchestrator.py:4476 `if is_stop_requested():` and :4483-4485), so the check is
> preprocessing-specific and absent. (Latent secondary defect: segmentation calls
> `is_stop_requested()` with no project_root while the UI writes `request_stop(project_root)` into
> project_root/.stop_requested, so the segmentation check may read the wrong path too — but for
> preprocessing the point is moot since nothing checks at all.)
>
> Bug B (closing GUI leaves launcher tree alive) — STILL PRESENT. bfs2/ui/streamlit_launcher.py:14 is
> a bare `raise SystemExit(subprocess.call(cmd))` — no Windows Job Object (no
> AssignProcessToJobObject), no process group (no CREATE_NEW_PROCESS_GROUP/setsid), no atexit/signal
> handler, no Streamlit on_session_end teardown. grep for
> `on_session_end|JobObject|CREATE_NEW_PROCESS_GROUP|setsid|atexit|killpg|psutil|terminate` across
> bfs2/ui/ and cli_launcher.py returns nothing. cli_launcher.py:61 even spawns `cmd /K` which
> intentionally keeps the window open. None of the orphan-teardown mechanisms the issue requests are
> implemented.

**Notes / remaining gap:**

Neither bug is fixed; no resolving PR exists in git log since v2.8.6. To resolve: (A) poll
is_stop_requested() at safe checkpoints in bfs2/preprocessing/orchestrator.py inner loops
(per-timepoint at line ~374, per-scene loops, and ideally between Cellpose/sliding-window batches in
label_free_prediction.py / denoise paths), raising StopProcessing, mirroring the pattern already in
segmentation/orchestrator.py:4476. Also fix the project_root mismatch: the UI writes
request_stop(project_root) but orchestrator checks is_stop_requested() with no arg — pass the same
project_root on both sides so the flag file paths agree. (B) Implement process-tree teardown in
bfs2/ui/streamlit_launcher.py — on Windows wrap children in a Job Object
(JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE), on POSIX use a process group + signal forwarding, and/or
register a Streamlit session-end callback that terminates orchestrator subprocesses and frees GPU
memory.

**Runtime test still warranted before closing?** No

Static evidence is conclusive: the preprocessing orchestrator has zero stop-flag references and the
launcher has zero process-tree teardown. No runtime test can show a fix that does not exist in the
source.

---

### #243 — ❓ Insufficient info

**Title:** Some path fields only accept Windows-style paths (C:\...); forward-slash equivalents (C:/..., /mnt/c/...) fail

**Resolving PR(s):** —

**Affected files:** `bfs2/utils/path_utils.py`, `bfs2/cli.py`, `bfs2/utils/scene_selection.py`, `tests/test_utils/test_path_utils.py`

**Investigator finding (confidence: high):**

> The issue is explicitly a placeholder: body states "The failing field has not been narrowed to a
> specific UI input" and "Exact field unknown — please request the reporter narrow this down before
> triaging." No specific symbol/string/field to verify a fix against.
>
> The repo HAS robust cross-platform path handling that already covers every form the issue names:
> - bfs2/utils/path_utils.py:81-100 is_windows_path() accepts both backslash and forward-slash drive
> letters: `if len(path_str) >= 2 and path_str[1] == ":": return path_str[0].isalpha()`.
> - path_utils.py:146-202 normalize_path() converts C:\ and C:/ to a consistent form; runtime check
> confirms normalize_path('C:/foo/file.czi')='C:/foo/file.czi',
> normalize_path('C:\\foo\\file.czi')='C:/foo/file.czi', /mnt/c/... and //allen/... all pass
> is_absolute_path.
> - bfs2/cli.py:147-155 _looks_like_absolute_path explicitly accepts both separators: `if
> len(path_str) >= 3 and path_str[1] == ":" and path_str[2] in ("\\", "/"): return True`.
> - Dedicated tests already exist: tests/test_utils/test_path_utils.py:73
> test_is_windows_path_drive_letter_forward_slash_returns_true and :166
> test_normalize_path_windows_to_posix asserting 'C:/Users/file.txt'.
>
> Adjacent path PRs found by content (NONE match the specific C:/ forward-slash-drive defect): #222
> (scene_selection.py _path_stem normalizes backslash on Linux — inverse direction), #397 (cli.py
> _coerce_input_path preserves cloud URLs from Path-mangling — different defect). Neither resolves a
> named field from this issue.

**Notes / remaining gap:**

The issue is a non-localized placeholder by its own admission, so it cannot be marked resolved or
not_addressed against a concrete defect. What's missing to verify/close: the reporter must pin down
(1) the exact field (GUI text input or CSV column) that rejects C:/... or /mnt/c/... paths, and (2)
the exact error/stack trace. Until then it is unverifiable. Note: the repo's general path
infrastructure (path_utils.py + cli._looks_like_absolute_path) already implements the issue's
"Possible Solution #1" (normalize at boundaries) and there are tests covering forward-slash drive
letters — so any still-broken field would be a narrow string-comparison site that bypasses these
helpers, which would need to be identified before a fix can be confirmed. No PR claims to resolve
issue #243's specific report; do not conflate #222/#397 with it.

**Runtime test still warranted before closing?** No

A meaningful runtime test would require the reporter to identify the specific failing UI/CSV field
and its error message. As written ("exact field unknown", no stack trace captured), there is nothing
concrete to reproduce or verify; static inspection already shows the path helpers accept all the
named forms.

---

### #244 — ✅ Resolved

**Title:** Deselecting a scene in Load Data has no effect; downstream processing still runs on it

**Resolving PR(s):** #221 fix(ui,api,orchestrators): honor filelist `selected` column in segment/track/features; #222 fix(utils): scene_selection handles Windows backslash paths on Linux; #283 fix(ui): expand multi-scene files into per-scene rows in CSV-of-paths mode; #400 fix(ui): match OME-Zarr scene folders in selection filtering

**Affected files:** `bfs2/utils/scene_selection.py`, `bfs2/ui/streamlit_app/pages/load_data.py`, `bfs2/ui/streamlit_app/pages/preprocessing.py`, `bfs2/preprocessing/orchestrator.py`, `bfs2/ui/streamlit_app/pages/segment.py`, `bfs2/ui/streamlit_app/pages/track.py`, `bfs2/ui/streamlit_app/pages/features.py`

**Investigator finding (confidence: high):**

> Both failure modes the issue describes are fixed. (1) UI persistence ("re-check yourself after a
> rerun"): load_data.py:2114-2131 adds a `_scene_selected_changed_by_table` guard so checkbox clicks
> are no longer undone by stale df values, and 2152-2168 auto-syncs each checkbox into `dataset_paths`
> and to CSV immediately ("no Apply button needed"). (2) Propagation to the orchestrator ("still runs
> on it"): preprocessing.py:2639-2656 flushes the live selection to the file-list CSV via
> `persist_selection_to_csv` before the run and ABORTS if the write fails ("aborting to avoid
> processing a stale scene selection"); Single Path mode at preprocessing.py:2674-2678 reads
> `selected` rows from `dataset_paths` into `single_path_scenes`, passed as `request_scenes`
> (PreprocessRequest.scenes) at 2721-2734. The orchestrator honors the column:
> orchestrator.py:1752-1755 `if "selected" in df.columns: df = df.loc[coerce_bool_series(...)]`. The
> shared helper bfs2/utils/scene_selection.py defines `get_selected_scene_keys` (consumed by
> segment.py:2664, track.py:2365, features.py:1687) and `coerce_bool_series`, whose docstring
> explicitly fixes the `bool("FALSE")==True` bug that previously round-tripped every row to True.
> Regression test tests/test_utils/test_scene_selection_user_scenario.py reproduces the exact 41-scene
> CZI scenario from this issue (rows 8/12/15 selected with Excel TRUE/FALSE strings) and asserts only
> those three scene folders survive filtering.

**Adversarial verification — confirmed: True** (final status: ✅ Resolved)

> Independently re-verified both failure modes are fixed in current code. (1) UI persistence:
> load_data.py:2114-2131 has the `_scene_selected_changed_by_table` guard preventing stale-df
> overwrite of checkbox clicks; 2149-2168 auto-syncs each checkbox into dataset_paths + CSV with no
> Apply button. (2) Propagation: CSV mode flushes via persist_selection_to_csv and aborts on write
> failure (preprocessing.py:2639-2656); the orchestrator at
> bfs2/preprocessing/orchestrator.py:1752-1755 filters df via coerce_bool_series(df["selected"])
> (investigator's path `bfs2/orchestrators/orchestrator.py` was wrong but line numbers and logic match
> the real file). Single Path mode reads selected scene_index rows into single_path_scenes
> (preprocessing.py:2674-2677) -> request_scenes -> PreprocessRequest.scenes (2734) -> orchestrator
> scenes= iteration. Downstream segment.py:2664, track.py:2365, features.py:1687 filter scene folders
> via get_selected_scene_keys, correctly handling None (skip) and empty-set (hard-stop error). The
> bool("FALSE")==True bug is killed by coerce_bool_series (scene_selection.py:38-61); _path_stem
> strips the .ome infix (lines 34-35) covering OME-Zarr folder matching (PR #400). Regression test
> tests/test_utils/test_scene_selection_user_scenario.py reproduces the exact 41-scene TRUE/FALSE
> scenario (rows 8/12/15) and all 5 tests PASS against current code (ran pytest, 5 passed).

_Residual risk:_

Single Path branch at preprocessing.py:2675 uses the naive .fillna(False).astype(bool) idiom rather
than coerce_bool_series; benign today because it reads the live in-memory dataset_paths populated
with Python bools by the checkboxes (load_data.py:2156-2158) and also passes integer request_scenes
independently, but it would silently treat string "FALSE" as truthy if that dataframe ever held
externally-loaded string values in Single Path mode.

**Runtime test still warranted before closing?** No

The fix is verifiable statically across the full chain (UI sync guard, CSV persistence with
abort-on-failure, PreprocessRequest.scenes wiring, orchestrator coerce_bool_series filter, and
downstream get_selected_scene_keys) and is covered by a dedicated regression test reproducing the
issue's exact 41-scene scenario. No GPU/dataset-dependent behavior is in question.

---

### #245 — 🟡 Partial

**Title:** Example CSV hardcoded lf_*_channel_index break for channel_count != 3 + string typo "Label Free" vs "Label-Free" silently corrupts cyto segmentation

**Resolving PR(s):** #204 fix(segmentation): LF composite pairing and ROI channel

**Affected files:** `bfs2/cli.py`, `bfs2/preprocessing/orchestrator.py`, `bfs2/config/_default_params.py`, `bfs2/ui/streamlit_app/pages/segment.py`, `bfs2/ui/streamlit_app/pages/preprocessing.py`

**Investigator finding (confidence: high):**

> Bug A (hardcoded lf_*_channel_index) — FIXED in code. Repo defaults are empty, not 3/4:
> _default_params.py:482-491 `lf_nuclei_channel_index Value:""`, `lf_cell_channel_index Value:""`
> (desc "auto-set"). They are auto-derived from channel_count at runtime: orchestrator.py:2205
> `n_real_channels = int(params.get("channel_count", 1))`, then orchestrator.py:2382-2384 / 3213-3215
> / 3860-3862 `params["lf_nuclei_channel_index"] = str(n_real_channels)` and `lf_cell_channel_index =
> str(n_real_channels + 1)`. UI mirrors this: preprocessing.py:1944-1945 / 2803-2805 and
> segment.py:406 `set_param("lf_nuclei_channel_index", str(_n_real))`. So for channel_count=1, indices
> auto-set to 1/2 (not 3/4).
>
> Bug B (string typo "Label Free" space vs "Label-Free" hyphen) — FIXED via case/space-insensitive
> normalization. cli.py:2434-2435 `_source_to_folder` maps BOTH `"Label Free": "LabelFree"  # legacy
> alias: older CSVs use the space variant` and `"Label-Free": "LabelFree"`. cli.py:2497
> `using_lf_nuclei = str(input_source).strip().lower() in {"label-free", "label free"}`, with matching
> helper at segment.py:40-41 `v = str(value).strip().lower(); return v in {"label-free", "label
> free"}`. Cyto index is then derived independently: cli.py:2538-2541 `cyto_idx =
> int(optional_param("lf_cell_channel_index", default=str(nuclei_idx + 1)))` and cli.py:2550
> `cyto_pattern = f"_C{cyto_idx}_"`, so cyto reads C2 (nuclei_idx+1), NOT the same C1 nuclei file the
> issue reported. The issue's symptom (typo -> exact-compare miss -> cyto fed C1 nuclei file) cannot
> occur with this normalization.
>
> Out of scope: the example CSV on the network share (\\allen\aics\lumenoid\...) is not in the repo —
> confirmed no shipped .csv contains the hardcoded 3/4 or the "seg_cell_input_source,Label Free" typo
> (grep returned nothing).

**Notes / remaining gap:**

Two of the three proposed fixes are landed in code: (A) lf_*_channel_index auto-derived from
channel_count with empty defaults, and (B) case/whitespace-insensitive Label-Free/Label Free
comparison plus independent cyto-index derivation. Classified "partial" only because fix #1 —
regenerating the shared example CSV on
\\allen\aics\lumenoid\bfs_models\configs_example_20xLabelfree\ with a generic default and the typo
corrected — is an artifact on a network share outside this repo and cannot be done/verified here.
Note also: even with empty-string defaults, a *user-copied* old CSV that still carries hardcoded
lf_nuclei_channel_index=3 will keep those values (params are only overwritten by the orchestrator
when label-free prediction actually runs in that session); the robust path is the share-CSV
regeneration, which remains open. PR #204 added the Bug-B normalization; the empty lf_* defaults
date to the _default_params.py creation in #207.

**Adversarial verification — confirmed: True** (final status: 🟡 Partial)

> Independently re-verified PR #204's fixes on the live GUI/CLI segmentation paths. Bug A (hardcoded
> lf_*_channel_index): defaults are empty in bfs2/config/_default_params.py:482-491 ("auto-set");
> bfs2/preprocessing/orchestrator.py:2205 reads n_real_channels=int(params.get("channel_count",1)) and
> lines 2382-2384/3213-3215/3860-3862 UNCONDITIONALLY overwrite
> lf_nuclei_channel_index=str(n_real_channels) and lf_cell_channel_index=str(n_real_channels+1) after
> LF prediction, so a copied CSV's =3/=4 is overwritten to the channel_count-derived value. GUI
> mirrors at segment.py:2440-2448. Bug B (typo "Label Free" space):
> bfs2/ui/streamlit_app/pages/segment.py:29-41 _is_label_free_source strips+lowercases and matches
> {"label-free","label free"}, applied per-compartment at 2434-2435; cyto channel at 2568-2569 derives
> cyto_idx=int(lf_cell_idx) from _using_lf_cell INDEPENDENTLY of nuclei, so a typo'd
> seg_cell_input_source still routes to the cell virtual channel (channel_count+1), never the C1
> nuclei file. CLI mirrors at cli.py:2497/2538-2541/2550. Confirmed PR #204 (commit d79de5fc) is in
> main. tests/test_segment_page_lf_source.py (5 tests) pass. The investigator cited "orchestrator.py"
> with the correct line numbers; the actual file is bfs2/preprocessing/orchestrator.py — numbers
> match.

_Residual risk:_

Three gaps. (1) The exact "any tif" legacy fallback the issue describes STILL EXISTS at
bfs2/segmentation/orchestrator.py:769-790 (find_all_input_files: when *_C{idx}_* glob finds 0 files
it falls back to ALL TIFs) — but it is only reached via run_segmentation_batch (calls at 4055/4103)
→ segment_batch_from_csv (4601), which neither the live GUI (segment.py:2946 uses run_segmentation)
nor CLI (cli.py:2847 uses run_segmentation with explicit per-pattern globs that hard-stop at
cli.py:2561-2566 with "No nuclei files matching") routes through. The foot-gun is dormant/legacy but
still exported. (2) Normalization only covers the two exact variants {"label-free","label free"};
the issue requested full alphanumeric-strip matching, so "labelfree"/"Label_Free" would still
mis-route. (3) The CLI standalone-segment path (cli.py:2499) trusts the CSV lf_nuclei_channel_index
without re-deriving from channel_count — it relies on preprocessing having run in-pipeline to
overwrite it; a stale =3 in standalone segment hard-stops (no silent any-tif) but produces zero
output rather than auto-correcting. (4) The example CSV on the network share (out of repo) is not
fixed by any code change.

**Runtime test still warranted before closing?** No

Both code-side defects are verifiable statically by reading the normalization map and the
channel_count-based auto-derivation. The remaining item (regenerating the network-share example CSV)
is an external artifact, not testable from the repo.

---

