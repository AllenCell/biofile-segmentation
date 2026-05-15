## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/242
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-14T15:48:57Z
- **Merge commit:** `6def1aa67b19338c2255374d7b134211cc2a048a`

---

## Original PR description

## Summary

Five-commit bundle resolving a long-running session of CP3 denoise and label-free preprocessing bugs on Blackwell GPUs. The headline issues:

- **`denoise_cyto3` was never actually used.** The CP3 runner had `model_type="denoise_cyto"` hardcoded and the orchestrator's selection was silently dropped. Now plumbed end-to-end via a new `--denoise_model` CLI arg.
- **CP3 denoise hit `CUBLAS_STATUS_NOT_INITIALIZED` on Blackwell SM 12.0.** Fixed by importing torch and priming CUDA before bioio/cellpose imports.
- **Histogram bin counts misrepresented the true intensity distribution.** Analyze Inputs / Analyze Outputs / Generate Float Stats all used `arr[::step]` strided subsampling that missed sparse high-intensity tails (e.g. mitotic nuclei). Replaced with full-array computation, bounded by a 2 GB byte cap with unbiased random-sample fallback for long timelapses. Bins bumped 100 → 400.
- **Camera hot pixels skewed percentile stats.** Now trim outliers at P99.99 before computing percentiles and histograms.
- **Generate Float Stats tried to load the file-list CSV as an image** when `dataset_paths` didn't fully resolve. Added per-scene path resolution + CSV-direct fallback, and now prefers the local Raw TIFF over a network ND2 round trip when the extracted file already exists.
- **`out_min` / `out_max` UI rejected negatives** despite label-free model outputs being signed.
- **Label-free silently failed with `No module named 'omegaconf'`** when Streamlit was launched from `cp3_3.13` instead of `bfs2_3.13`. Added a `Label-free env:` diagnostic log line so this self-diagnoses in the run log.
- **CP3 runner sets `cudnn.benchmark=False`** to skip per-shape kernel autotune on Blackwell. (Verified active in logs; cuBLASLt heuristic search remains as a one-time per-subprocess cost we accept for now.)

## Commits

1. `cc661fe` — CP3 denoise cuBLAS init + true-distribution float stats (import-order fix + module-level float-stats helpers with byte cap)
2. `2c974ac` — 200-bin histograms for analyze inputs + float stats
3. `f78e84a` — bump histogram bins to 400 for finer resolution
4. `1cbb9ff` — trim hot-pixel outliers before histogram/percentile stats (P99.99 trim)
5. `6a8e683` — wire denoise_cyto3 model + UX fixes (model name plumbing, cudnn.benchmark=False, label-free env diagnostic, Generate Float Stats local-Raw-first + multi-scene resolution, negative out_min/out_max)

## Test plan

- [ ] Run preprocessing with `denoise_cyto3` selected; confirm CP3 runner log shows `5 denoise_cyto3 model(s) loaded on GPU 0/1` (not `denoise_cyto`)
- [ ] Verify `cudnn.benchmark=False (False = skip autotune)` log line appears in CP3 subprocess output
- [ ] Open Preprocessing → Denoise → Analyze Inputs on a known dataset, confirm P99.9 reflects the true tail and histogram bins above the bulk of the distribution are non-zero where expected
- [ ] Click Generate Float Stats while in CSV-input mode with a multi-scene CSV; confirm it loads the correct scene's image (not the CSV) and reads from local Raw TIFF when available (instant) rather than network ND2 (~10s for 442 MB)
- [ ] Enter a negative `Out Min` value for a label-free model in Constant Rescaling and confirm the UI accepts it
- [ ] Launch Streamlit from `cp3_3.13` and verify the `Label-free env:` log line surfaces the bad env immediately
- [ ] Long timelapse (>=50 TPs): denoise float stats should report `samples_used=536870912` (2 GB cap) rather than OOM

🤖 Generated with [Claude Code](https://claude.com/claude-code)

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->
## Summary by CodeRabbit

* **New Features**
  * Selectable denoise model via CLI.
  * Configurable outlier-trimming for intensity and float statistics.
  * Manual output-range inputs now accept negative values.

* **Improvements**
  * Memory-capped float-statistics accumulation with trimmed-percentile computation.
  * Scene-aware path resolution and local TIFF fallback for label-free inputs.
  * Environment diagnostics and adjusted CUDA/cuDNN initialization for more reliable GPU behavior.

* **Tests**
  * New unit tests for denoise float-stats, intensity analysis, and label-free env diagnostics.

<!-- review_stack_entry_start -->

[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/242)

<!-- review_stack_entry_end -->
<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Reviews on personal PR

### COMMENTED — @coderabbitai[bot] (2026-05-13T21:10:04Z)

**Actionable comments posted: 6**

> [!CAUTION]
> Some comments are outside the diff and can’t be posted inline due to platform limitations.
> 
> 
> 
> <details>
> <summary>⚠️ Outside diff range comments (2)</summary><blockquote>
> 
> <details>
> <summary>bfs2/ui/streamlit_app/pages/preprocessing.py (1)</summary><blockquote>
> 
> `1972-1977`: _🛠️ Refactor suggestion_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Guard `lf_intensity_scene_select` before creating the selectbox.**
> 
> This widget is keyed and its options are dynamic. When the selected scenes change, Streamlit can keep a stale value that is no longer in `scene_options`, which makes the control drift to the wrong scene or reset unpredictably.
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
>      with ctrl1:
> +        if (
> +            "lf_intensity_scene_select" not in st.session_state
> +            or st.session_state["lf_intensity_scene_select"] not in scene_options
> +        ):
> +            st.session_state["lf_intensity_scene_select"] = scene_options[0]
>          selected_scene = st.selectbox(
>              "Scene",
>              options=scene_options,
>              format_func=lambda s: f"Scene S{s}",
>              key="lf_intensity_scene_select",
> ```
> </details>
> 
>  
> 
> As per coding guidelines, `Always validate Streamlit session state against current options before creating selectbox/multiselect widgets - guard pattern: if key not in st.session_state or st.session_state[key] not in options:`
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/ui/streamlit_app/pages/preprocessing.py` around lines 1972 - 1977,
> Validate and guard the Streamlit session state key "lf_intensity_scene_select"
> against the dynamic options before creating the selectbox: check if
> "lf_intensity_scene_select" is in st.session_state and that
> st.session_state["lf_intensity_scene_select"] is one of the current
> scene_options, and if not set it to a safe default (e.g., scene_options[0] or
> None) so that the subsequent call to selected_scene = st.selectbox(...,
> key="lf_intensity_scene_select") uses a valid value and cannot drift to a
> stale/invalid selection.
> ```
> 
> </details>
> 
> </blockquote></details>
> <details>
> <summary>bfs2/preprocessing/denoise_cp3_runner.py (1)</summary><blockquote>
> 
> `1584-1606`: _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Don't write merged multi-scene stats into each scene folder.**
> 
> `denoiser.get_float_stats()` is now aggregated across the entire flat task queue, but this block writes that same combined payload to every scene's `float_stats.json`. If scenes have different exposures or content, the UI will show identical per-scene stats and recommend the wrong thresholds.
> 
> Key the accumulator by `(scene_key, channel)` before writing, or emit one explicit batch-level stats file instead of pretending these are scene-local.
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/preprocessing/denoise_cp3_runner.py` around lines 1584 - 1606, The
> current code takes denoiser.get_float_stats() (aggregated across the flat queue)
> and blindly writes that same combined payload into each scene's float_stats.json
> and float_stats_ch{ch_id}.json, producing misleading per-scene stats; change the
> write logic so you either 1) only write per-scene files when the stats payload
> is keyed by scene (e.g., channel_float_stats is a mapping like {scene_key:
> {ch_id: stats}} and iterate scene_key to write scene-local files), or 2) emit a
> single batch-level stats file (e.g., batch_float_stats.json) in a common output
> dir and stop writing the combined stats into each entry of scene_out_dirs;
> adjust the block that currently references denoiser.get_float_stats(),
> scene_out_dirs, float_stats.json and float_stats_ch{ch_id}.json to follow one of
> these two behaviors so per-scene files are only written from scene-scoped data.
> ```
> 
> </details>
> 
> </blockquote></details>
> 
> </blockquote></details>

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Inline comments:
In `@bfs2/preprocessing/denoise_cp3_runner.py`:
- Around line 201-220: The current capped sampling in the block using
remaining/keep_n and rng.permutation biases toward early frames and can allocate
O(arr.size) indices; replace this logic with an unbiased reservoir-sampling
approach so every voxel seen so far has equal probability of being retained:
when processing a new frame/array (arr) update a running counter of total items
seen (e.g., total_seen) and either (a) if there is still capacity append
uniformly sampled items from arr to flats, or (b) if capacity is full perform
reservoir replacement by drawing the appropriate number of random global indices
to evict and replace with randomly selected values from the incoming arr (use
Generator.integers for selection without materializing large arrays). Update
current_bytes and total_seen accordingly and remove any use of
rng.permutation(arr.size) to avoid O(N) allocations; reference variables: cap,
current_bytes, keep_n, rng, flats, arr, and the overflow branch to locate where
to swap in reservoir logic.

In `@bfs2/preprocessing/denoise.py`:
- Line 727: The raw print call printing denoise_model should be replaced with a
structured log emitted inside the existing context_scope so analysis/stage
metadata is preserved; wrap the code that prints denoise_model with with
context_scope(analysis_id=..., stage=...) (reuse the same analysis_id/stage
already used in this preprocessing flow) and call the module logger (e.g.,
logger.info or process_logger.info) to log the denoise_model value instead of
print, referencing the denoise_model variable and keeping the message concise
and descriptive so downstream tooling can parse it.
- Line 726: The code sets denoise_model by stripping params.get("denoise_model",
"denoise_cyto3") but doesn't guard against a present-but-whitespace value;
change the logic that assigns denoise_model (the variable `denoise_model` in
denoise.py) so that after calling .strip() you check for an empty string and, if
empty, fall back to the default "denoise_cyto3" (i.e., use the stripped value
only if non-empty, otherwise use the default).

In `@bfs2/preprocessing/intensity_analysis.py`:
- Around line 110-113: The current histogram path stores every img.ravel() in
flats and then np.concatenate(flats), which is unbounded and doubles peak
memory; change to a capped random-sample accumulation (e.g., maintain a
MAX_SAMPLES constant and for each image sample min(remaining, sample_size)
voxels uniformly at random from img.ravel() using np.random.choice without
replacement or a reservoir-sampling approach) and append only those sampled
subsets to flats so the total concatenated array never exceeds MAX_SAMPLES;
apply the same capped-sampling replacement logic to the second occurrence
referenced around lines 167-173 so both UI histogram paths use bounded memory.

In `@bfs2/ui/streamlit_app/pages/preprocessing.py`:
- Around line 487-500: The float histogram renderer is clamping the x-axis to 0,
which prevents displaying negative ranges even though the UI inputs
(sm.number_input with param_name f"{param_prefix}{ch}_out_min" and
f"{param_prefix}{ch}_out_max" stored under state keys
f"{state_prefix}_{param_prefix}{ch}_out_min" / _out_max) allow negatives; update
the histogram plotting code to read the current out_min/out_max from state and
set the histogram x-axis limits to those values (or at least min(out_min,
current_min_data) and max(out_max, current_max_data)) instead of forcing a lower
bound of 0 so signed label-free outputs can be inspected.
- Around line 1935-1951: The loop that populates resolved_paths_by_scene
incorrectly converts missing values to the string "nan", preventing the CSV/raw
fallback; update the block that iterates selected_rows (using
selected_rows.iterrows and row["path"]) to skip assignments when the path is
null/NaN/empty by checking pandas.isna or a truthy non-empty string (e.g., only
call str(row["path"]) and assign to
resolved_paths_by_scene[int(row["scene_index"])] after verifying
pd.notna(row["path"]) and row["path"] != ""); keep the existing exception
handling but ensure you do not insert "nan" or empty strings into
resolved_paths_by_scene so the raw_path CSV fallback can run correctly.

---

Outside diff comments:
In `@bfs2/preprocessing/denoise_cp3_runner.py`:
- Around line 1584-1606: The current code takes denoiser.get_float_stats()
(aggregated across the flat queue) and blindly writes that same combined payload
into each scene's float_stats.json and float_stats_ch{ch_id}.json, producing
misleading per-scene stats; change the write logic so you either 1) only write
per-scene files when the stats payload is keyed by scene (e.g.,
channel_float_stats is a mapping like {scene_key: {ch_id: stats}} and iterate
scene_key to write scene-local files), or 2) emit a single batch-level stats
file (e.g., batch_float_stats.json) in a common output dir and stop writing the
combined stats into each entry of scene_out_dirs; adjust the block that
currently references denoiser.get_float_stats(), scene_out_dirs,
float_stats.json and float_stats_ch{ch_id}.json to follow one of these two
behaviors so per-scene files are only written from scene-scoped data.

In `@bfs2/ui/streamlit_app/pages/preprocessing.py`:
- Around line 1972-1977: Validate and guard the Streamlit session state key
"lf_intensity_scene_select" against the dynamic options before creating the
selectbox: check if "lf_intensity_scene_select" is in st.session_state and that
st.session_state["lf_intensity_scene_select"] is one of the current
scene_options, and if not set it to a safe default (e.g., scene_options[0] or
None) so that the subsequent call to selected_scene = st.selectbox(...,
key="lf_intensity_scene_select") uses a valid value and cannot drift to a
stale/invalid selection.
```

</details>

<details>
<summary>🪄 Autofix (Beta)</summary>

Fix all unresolved CodeRabbit comments on this PR:

- [ ] <!-- {"checkboxId": "4b0d0e0a-96d7-4f10-b296-3a18ea78f0b9"} --> Push a commit to this branch (recommended)
- [ ] <!-- {"checkboxId": "ff5b1114-7d8c-49e6-8ac1-43f82af23a33"} --> Create a new PR with the fixes

</details>

---

<details>
<summary>ℹ️ Review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `315ccf04-5b1c-4978-bda8-4694fea33c09`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 4335b3b7653d32d69e84bb73946df5163cdfc470 and 6a8e683f128e1be6962dbf05d29d6c0ec06410aa.

</details>

<details>
<summary>📒 Files selected for processing (5)</summary>

* `bfs2/preprocessing/denoise.py`
* `bfs2/preprocessing/denoise_cp3_runner.py`
* `bfs2/preprocessing/intensity_analysis.py`
* `bfs2/preprocessing/label_free_prediction.py`
* `bfs2/ui/streamlit_app/pages/preprocessing.py`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

### COMMENTED — @coderabbitai[bot] (2026-05-13T21:46:02Z)

**Actionable comments posted: 1**

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Inline comments:
In `@tests/test_preprocessing/test_intensity_analysis.py`:
- Line 10: The test function names (e.g., test_trim_high_outliers_empty_array,
the test at line ~29, and the test at line ~43) do not follow the required
test_<function>_<scenario>_<outcome> convention; rename them to include an
explicit outcome token (suggestions:
test_trim_high_outliers_empty_array_returns_zero_threshold,
test_trim_high_outliers_top_tail_present_trims_outliers,
test_trim_high_outliers_custom_percentile_provided_lowers_threshold) and add a
one-line docstring to each describing what the test verifies; update any
references or imports if renamed to keep tests runnable.
```

</details>

<details>
<summary>🪄 Autofix (Beta)</summary>

Fix all unresolved CodeRabbit comments on this PR:

- [ ] <!-- {"checkboxId": "4b0d0e0a-96d7-4f10-b296-3a18ea78f0b9"} --> Push a commit to this branch (recommended)
- [ ] <!-- {"checkboxId": "ff5b1114-7d8c-49e6-8ac1-43f82af23a33"} --> Create a new PR with the fixes

</details>

---

<details>
<summary>ℹ️ Review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `765adfd9-d408-4d36-a712-1cfdb8fface1`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 98d72793c4f536383e615135063fcb39bdc57b36 and 9fe9caa8353b3ee124941c09bd011333dd00a0c4.

</details>

<details>
<summary>📒 Files selected for processing (2)</summary>

* `tests/test_preprocessing/test_denoise_cp3_runner.py`
* `tests/test_preprocessing/test_intensity_analysis.py`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

### COMMENTED — @coderabbitai[bot] (2026-05-13T21:57:31Z)

**Actionable comments posted: 1**

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Inline comments:
In `@tests/test_preprocessing/test_label_free_env_diagnostic.py`:
- Around line 31-33: The test currently collects diagnostic entries into
env_logs with env_logs = [r for r in caplog.records if
r.message.startswith("Label-free env:")] but only asserts non-empty; change the
assertion to require exactly one entry (e.g., assert len(env_logs) == 1) so
duplicate logs fail the test, and apply the same change to the other occurrence
that collects env_logs at the later block (the second usage around lines 57-59)
to ensure both checks enforce a single diagnostic log.
```

</details>

<details>
<summary>🪄 Autofix (Beta)</summary>

Fix all unresolved CodeRabbit comments on this PR:

- [ ] <!-- {"checkboxId": "4b0d0e0a-96d7-4f10-b296-3a18ea78f0b9"} --> Push a commit to this branch (recommended)
- [ ] <!-- {"checkboxId": "ff5b1114-7d8c-49e6-8ac1-43f82af23a33"} --> Create a new PR with the fixes

</details>

---

<details>
<summary>ℹ️ Review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `a52d0abb-98f7-4d1a-985e-9b10045f0f7c`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 9fe9caa8353b3ee124941c09bd011333dd00a0c4 and bf696897e1afea44154636af5789e7fd52c85308.

</details>

<details>
<summary>📒 Files selected for processing (2)</summary>

* `tests/test_preprocessing/test_intensity_analysis.py`
* `tests/test_preprocessing/test_label_free_env_diagnostic.py`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

---

## Inline review comments

**`bfs2/preprocessing/denoise_cp3_runner.py` L220** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _🏗️ Heavy lift_
> 
> **The capped sampler is still biased toward the earliest timepoints.**
> 
> After the buffer fills, later volumes only contribute if there is leftover budget; once that hits zero they are dropped entirely. On long timelapses with bleaching or drift, `p99`/histogram results will be dominated by the start of the run instead of being an unbiased sample across all frames.
> 
> The overflow branch also uses `rng.permutation(arr.size)`, which materializes O(`arr.size`) indices and can blow past the very memory cap this code is trying to enforce.
> 
> Use reservoir sampling, or periodically resample the already-retained buffer, so every voxel seen so far has equal probability of staying in the capped sample.
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/preprocessing/denoise_cp3_runner.py` around lines 201 - 220, The current
> capped sampling in the block using remaining/keep_n and rng.permutation biases
> toward early frames and can allocate O(arr.size) indices; replace this logic
> with an unbiased reservoir-sampling approach so every voxel seen so far has
> equal probability of being retained: when processing a new frame/array (arr)
> update a running counter of total items seen (e.g., total_seen) and either (a)
> if there is still capacity append uniformly sampled items from arr to flats, or
> (b) if capacity is full perform reservoir replacement by drawing the appropriate
> number of random global indices to evict and replace with randomly selected
> values from the incoming arr (use Generator.integers for selection without
> materializing large arrays). Update current_bytes and total_seen accordingly and
> remove any use of rng.permutation(arr.size) to avoid O(N) allocations; reference
> variables: cap, current_bytes, keep_n, rng, flats, arr, and the overflow branch
> to locate where to swap in reservoir logic.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:medusa:grasshopper -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->

**`bfs2/preprocessing/denoise.py` L726** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Guard against blank `denoise_model` values.**
> 
> If `params["denoise_model"]` is present but whitespace, this becomes an empty argument and can fail downstream with a less clear error. Fallback after `.strip()`.
> 
>  
> 
> <details>
> <summary>Suggested patch</summary>
> 
> ```diff
> -    denoise_model = str(params.get("denoise_model", "denoise_cyto3")).strip()
> +    denoise_model = str(params.get("denoise_model", "denoise_cyto3")).strip() or "denoise_cyto3"
> ```
> </details>
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/preprocessing/denoise.py` at line 726, The code sets denoise_model by
> stripping params.get("denoise_model", "denoise_cyto3") but doesn't guard against
> a present-but-whitespace value; change the logic that assigns denoise_model (the
> variable `denoise_model` in denoise.py) so that after calling .strip() you check
> for an empty string and, if empty, fall back to the default "denoise_cyto3"
> (i.e., use the stripped value only if non-empty, otherwise use the default).
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commits 0f761d7 to 3f5af59

**`bfs2/preprocessing/denoise.py` L727** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Replace raw `print` with structured logging context.**
> 
> Line 727 introduces unstructured stdout logging in preprocessing flow. Please emit this via structured logging within `context_scope` so analysis/stage metadata is preserved.
> 
>  
> 
> As per coding guidelines, `bfs2/{preprocessing,segmentation,tracking,features,cli,service}/**/*.py`: "Use context variables for structured logging via `with context_scope(analysis_id=..., stage=...)` - do not use unstructured logging".
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/preprocessing/denoise.py` at line 727, The raw print call printing
> denoise_model should be replaced with a structured log emitted inside the
> existing context_scope so analysis/stage metadata is preserved; wrap the code
> that prints denoise_model with with context_scope(analysis_id=..., stage=...)
> (reuse the same analysis_id/stage already used in this preprocessing flow) and
> call the module logger (e.g., logger.info or process_logger.info) to log the
> denoise_model value instead of print, referencing the denoise_model variable and
> keeping the message concise and descriptive so downstream tooling can parse it.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->

**`bfs2/preprocessing/intensity_analysis.py` L113** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _🏗️ Heavy lift_
> 
> **The new histogram path is unbounded in memory.**
> 
> Keeping every `img.ravel()` in `flats` and then `np.concatenate(flats)` scales with the full sampled dataset and doubles peak memory during concatenate. A handful of large Z-stacks is enough to push the Streamlit process into multi-GB allocations or OOM.
> 
> Please put the same capped accumulation/random-sample strategy here that the CP3 runner now uses, instead of retaining every voxel for the UI path.
> 
>  
> 
> 
> Also applies to: 167-173
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/preprocessing/intensity_analysis.py` around lines 110 - 113, The current
> histogram path stores every img.ravel() in flats and then np.concatenate(flats),
> which is unbounded and doubles peak memory; change to a capped random-sample
> accumulation (e.g., maintain a MAX_SAMPLES constant and for each image sample
> min(remaining, sample_size) voxels uniformly at random from img.ravel() using
> np.random.choice without replacement or a reservoir-sampling approach) and
> append only those sampled subsets to flats so the total concatenated array never
> exceeds MAX_SAMPLES; apply the same capped-sampling replacement logic to the
> second occurrence referenced around lines 167-173 so both UI histogram paths use
> bounded memory.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:medusa:grasshopper -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commits 0f761d7 to 3f5af59

**`bfs2/ui/streamlit_app/pages/preprocessing.py` L500** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Show the negative side of the float histogram too.**
> 
> These inputs now allow negative thresholds, but the float histogram renderer still clamps the x-axis to `0`. For signed label-free outputs, users can set negative `out_min`/`out_max` values they cannot actually inspect in the plot.
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/ui/streamlit_app/pages/preprocessing.py` around lines 487 - 500, The
> float histogram renderer is clamping the x-axis to 0, which prevents displaying
> negative ranges even though the UI inputs (sm.number_input with param_name
> f"{param_prefix}{ch}_out_min" and f"{param_prefix}{ch}_out_max" stored under
> state keys f"{state_prefix}_{param_prefix}{ch}_out_min" / _out_max) allow
> negatives; update the histogram plotting code to read the current
> out_min/out_max from state and set the histogram x-axis limits to those values
> (or at least min(out_min, current_min_data) and max(out_max, current_max_data))
> instead of forcing a lower bound of 0 so signed label-free outputs can be
> inspected.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:medusa:grasshopper -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->

**`bfs2/ui/streamlit_app/pages/preprocessing.py` L1961** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Skip unresolved scene paths when populating `resolved_paths_by_scene`.**
> 
> `str(row["path"])` will turn missing values into `"nan"`, so the per-scene lookup wins and the CSV/raw fallback never runs. `Generate Float Stats` then tries to load a nonexistent source for that scene instead of falling back cleanly.
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
>                  if "path" in selected_rows.columns:
>                      for _, row in selected_rows.iterrows():
> +                        path_str = str(row["path"]).strip()
> +                        if not path_str or path_str.lower() == "nan":
> +                            continue
>                          try:
> -                            resolved_paths_by_scene[int(row["scene_index"])] = str(row["path"])
> +                            resolved_paths_by_scene[int(row["scene_index"])] = path_str
>                          except (ValueError, TypeError):
>                              continue
> ```
> </details>
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/ui/streamlit_app/pages/preprocessing.py` around lines 1935 - 1951, The
> loop that populates resolved_paths_by_scene incorrectly converts missing values
> to the string "nan", preventing the CSV/raw fallback; update the block that
> iterates selected_rows (using selected_rows.iterrows and row["path"]) to skip
> assignments when the path is null/NaN/empty by checking pandas.isna or a truthy
> non-empty string (e.g., only call str(row["path"]) and assign to
> resolved_paths_by_scene[int(row["scene_index"])] after verifying
> pd.notna(row["path"]) and row["path"] != ""); keep the existing exception
> handling but ensure you do not insert "nan" or empty strings into
> resolved_paths_by_scene so the raw_path CSV fallback can run correctly.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:medusa:grasshopper -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commits 0f761d7 to 3f5af59

**`tests/test_preprocessing/test_intensity_analysis.py` L10** — @coderabbitai[bot]:

> _🛠️ Refactor suggestion_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Align test names with the required `<function>_<scenario>_<outcome>` format.**
> 
> These three names don’t clearly include an explicit outcome token per the repository test naming rule. Consider:
> - `test_trim_high_outliers_empty_array_returns_zero_threshold`
> - `test_trim_high_outliers_top_tail_present_trims_outliers`
> - `test_trim_high_outliers_custom_percentile_provided_lowers_threshold`
> 
>  
> 
> As per coding guidelines `tests/**/*.py`: `Use test naming convention test_<function>_<scenario>_<outcome>() with docstring describing what the test verifies`.
> 
> 
> Also applies to: 29-29, 43-43
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@tests/test_preprocessing/test_intensity_analysis.py` at line 10, The test
> function names (e.g., test_trim_high_outliers_empty_array, the test at line ~29,
> and the test at line ~43) do not follow the required
> test_<function>_<scenario>_<outcome> convention; rename them to include an
> explicit outcome token (suggestions:
> test_trim_high_outliers_empty_array_returns_zero_threshold,
> test_trim_high_outliers_top_tail_present_trims_outliers,
> test_trim_high_outliers_custom_percentile_provided_lowers_threshold) and add a
> one-line docstring to each describing what the test verifies; update any
> references or imports if renamed to keep tests runnable.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commits 0f761d7 to 4008600

**`tests/test_preprocessing/test_label_free_env_diagnostic.py` L33** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Assert exactly one diagnostic log entry.**
> 
> Line 32 says “exactly one” but only checks non-empty; same pattern at Line 58. This can miss duplicate-log regressions.
> 
>  
> 
> <details>
> <summary>Proposed patch</summary>
> 
> ```diff
> -    assert env_logs, "expected exactly one Label-free env: log line"
> +    assert len(env_logs) == 1, "expected exactly one Label-free env: log line"
> @@
> -    assert env_logs
> +    assert len(env_logs) == 1
> ```
> </details>
> 
> 
> Also applies to: 57-59
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@tests/test_preprocessing/test_label_free_env_diagnostic.py` around lines 31 -
> 33, The test currently collects diagnostic entries into env_logs with env_logs =
> [r for r in caplog.records if r.message.startswith("Label-free env:")] but only
> asserts non-empty; change the assertion to require exactly one entry (e.g.,
> assert len(env_logs) == 1) so duplicate logs fail the test, and apply the same
> change to the other occurrence that collects env_logs at the later block (the
> second usage around lines 57-59) to ensure both checks enforce a single
> diagnostic log.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commits 0f761d7 to 3f5af59

---

## Conversation

**@coderabbitai[bot]** (2026-05-13T21:03:24Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
<!-- This is an auto-generated comment: review paused by coderabbit.ai -->

> [!NOTE]
> ## Reviews paused
> 
> It looks like this branch is under active development. To avoid overwhelming you with review comments due to an influx of new commits, CodeRabbit has automatically paused this review. You can configure this behavior by changing the `reviews.auto_review.auto_pause_after_reviewed_commits` setting.
> 
> Use the following commands to manage reviews:
> - `@coderabbitai resume` to resume automatic reviews.
> - `@coderabbitai review` to trigger a single review.
> 
> Use the checkboxes below for quick actions:
> - [ ] <!-- {"checkboxId": "7f6cc2e2-2e4e-497a-8c31-c9e4573e93d1"} --> ▶️ Resume reviews
> - [ ] <!-- {"checkboxId": "e9bb8d72-00e8-4f67-9cb2-caf3b22574fe"} --> 🔍 Trigger review

<!-- end of auto-generated comment: review paused by coderabbit.ai -->
<!-- walkthrough_start -->

## Walkthrough

Refactors denoise and intensity-analysis stats from strided sampling to bounded per-channel float accumulation with high-percentile outlier trimming, adds a configurable Cellpose denoise model CLI option, adjusts CUDA/cuDNN startup ordering, improves label-free UI path resolution and diagnostics, and adds unit tests for the new helpers.

## Changes

**Denoise model flexibility and statistics infrastructure**

|Layer / File(s)|Summary|
|---|---|
|**Denoise model selection infrastructure** <br> `bfs2/preprocessing/denoise.py`, `bfs2/preprocessing/denoise_cp3_runner.py`|`build_denoise_command()` reads `denoise_model` from params (default `denoise_cyto3`) and includes `--denoise_model` in the CP3 runner invocation. The runner adds the CLI argument and initializes `cp_denoise.DenoiseModel` using `args.denoise_model` in both per-request and default-GPU branches.|
|**Float-statistics helper infrastructure** <br> `bfs2/preprocessing/denoise_cp3_runner.py`, `bfs2/preprocessing/intensity_analysis.py`|New helpers/constants cap per-channel retained float bytes with unbiased random sampling when exceeded and compute final stats by trimming high-percentile outliers before percentile/histogram/mode calculations. `intensity_analysis.py` adds `OUTLIER_TRIM_HI_PERCENTILE` and a trim helper.|
|**ThreadedDenoiser float-statistics refactor with CUDA tuning** <br> `bfs2/preprocessing/denoise_cp3_runner.py`|`_update_float_stats` now stores bounded per-channel flats plus min/max and byte counts; `get_float_stats` computes trimmed histograms/percentiles from those flats. CUDA/cuDNN startup ordering is adjusted and `torch.backends.cudnn.benchmark` is re-asserted after importing `cellpose`. Threaded-mode prints per-channel stats including `samples_used`.|
|**Sequential denoiser float-statistics refactor** <br> `bfs2/preprocessing/denoise_cp3_runner.py`|Sequential mode accumulates bounded per-channel flats (min/max/bytes) via `_accumulate_for_stats` instead of strided sampling, then computes final stats with `_compute_float_stats_from_flats` and records `samples_used`.|
|**Intensity analysis outlier trimming** <br> `bfs2/preprocessing/intensity_analysis.py`|`analyze_channel_intensities()` and `compute_float_stats()` collect full flattened arrays, apply high-outlier trimming before computing percentiles (p95/p99/p99.9) and histograms, and add `trim_hi`/`trim_hi_percentile` to returned histogram/stats metadata.|
|**Label-free diagnostics and UI enhancements** <br> `bfs2/preprocessing/label_free_prediction.py`, `bfs2/ui/streamlit_app/pages/preprocessing.py`|Adds OmegaConf import probe and runtime logging in `preload_lf_models`. Manual float rescale inputs now allow negative values. Raw-path resolution builds per-scene maps and can load CSV `File Path` headers; brightfield loading prefers scene-specific cached Raw TIFFs with fallback to cached Z-stacks. Error-message formatting condensed.|
|**Tests for stats and trimming helpers** <br> `tests/test_preprocessing/*`|Adds unit tests for `_accumulate_for_stats` and `_compute_float_stats_from_flats` in the denoise runner, expands intensity-analysis trimming tests, and adds label-free env-diagnostic tests.|

## Sequence Diagram(s)

No sequence diagrams generated.

## Estimated code review effort

🎯 4 (Complex) | ⏱️ ~45 minutes

## Possibly related PRs

- [derekthirstrup/BFS#176](https://github.com/AllenCell/biofile-segmentation/pull/176): Overlaps `build_denoise_command()` changes (CP3 Python/venv resolution).  
- [derekthirstrup/BFS#178](https://github.com/AllenCell/biofile-segmentation/pull/178): Overlapping CP3 runner command-construction and denoise invocation edits.  
- [derekthirstrup/BFS#175](https://github.com/AllenCell/biofile-segmentation/pull/175): Related changes to CP3 subprocess command construction.

<!-- walkthrough_end -->
<!-- pre_merge_checks_walkthrough_start -->

<details>
<summary>🚥 Pre-merge checks | ✅ 5</summary>

<details>
<summary>✅ Passed checks (5 passed)</summary>

|         Check name         | Status   | Explanation                                                                                                                                                                                                                         |
| :------------------------: | :------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|         Title check        | ✅ Passed | The title accurately summarizes the main changes: CP3 denoise fixes and label-free preprocessing UX improvements are the primary focus across all file changes.                                                                     |
|      Description check     | ✅ Passed | The description is detailed and comprehensive, covering the five main issues, the commits, and a test plan. However, it does not follow the template structure (missing sections like Type of Change, Testing, Code Quality, etc.). |
|     Docstring Coverage     | ✅ Passed | Docstring coverage is 87.50% which is sufficient. The required threshold is 80.00%.                                                                                                                                                 |
|     Linked Issues check    | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                                                                            |
| Out of Scope Changes check | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                                                                            |

</details>

<sub>✏️ Tip: You can configure your own custom pre-merge checks in the settings.</sub>

</details>

<!-- pre_merge_checks_walkthrough_end -->
<!-- announcements_start -->

> [!TIP]
> <details>
> <summary>💬 Introducing Slack Agent: The best way for teams to turn conversations into code.</summary>
> 
> [Slack Agent](https://www.coderabbit.ai/agent) is built on CodeRabbit's deep understanding of your code, so your team can collaborate across the entire SDLC without losing context.
> 
> - Generate code and open pull requests
> - Plan features and break down work
> - Investigate incidents and troubleshoot customer tickets together
> - Automate recurring tasks and respond to alerts with triggers
> - Summarize progress and report instantly
> 
> Built for teams:
> 
> - **Shared memory** across your entire org—no repeating context
> - **Per-thread sandboxes** to safely plan and execute work
> - **Governance built-in**—scoped access, auditability, and budget controls
> 
> One agent for your entire SDLC. Right inside Slack.
> 
> 👉 [Get started](https://agent.coderabbit.ai/)
> 
> </details>

<!-- announcements_end -->
<!-- tips_start -->

---




<sub>Comment `@coderabbitai help` to get the list of available commands and usage tips.</sub>

<!-- tips_end -->
<!-- internal state start -->


<!-- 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= -->

<!-- internal state end -->

**@codecov[bot]** (2026-05-13T21:10:45Z):

## [Codecov](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/242?dropdown=coverage&src=pr&el=h1&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) Report
:x: Patch coverage is `50.32680%` with `76 lines` in your changes missing coverage. Please review.


---

_AllenCell PR body truncated at ~65 KiB (personal PR had 71675 chars of metadata + comments). See the Source PR link above for the full conversation._