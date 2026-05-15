## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/240
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-12T21:48:31Z
- **Merge commit:** `4335b3b7653d32d69e84bb73946df5163cdfc470`

---

## Original PR description

## Summary

- Features page now exposes label-free virtual channels (e.g., C3, C4 when n_real=3) in the channel selector when a `LabelFree*` source is included in the input-source multiselect
- New pure helper `_detect_channel_indices` scans every selected source (not just the first), with sensible fallbacks for pending sources (LF → `lf_nuclei_channel_index` / `lf_cell_channel_index`; real → `range(channel_count)`)
- `_resolve_channel_display_name` labels LF channels as `Label-Free Nuclei (C{i})` / `Label-Free Cell (C{i})` while keeping `ch{i}_name` for real channels

## Bug

Three issues in `render_channels_tab` made label-free channels unselectable:

1. Only `feat_input_source_list[0]` was scanned — second source (e.g. `LabelFree_Crop`) was ignored.
2. Detection was gated on `channel_count == 0`, so it never re-ran when the user changed source selection.
3. `channel_count = len(channels)` collapsed the index set to a count, then `range(channel_count)` iterated indices 0..N-1 — missing virtual indices above `n_real_channels`.

Result: with both `FixedOffsetCorrected_Crop` and `LabelFree_Crop` selected, only real channels appeared. The LF channels (C3, C4 in a 3-real-channel setup) were silently dropped during feature extraction.

## Test plan

- [x] `pytest tests/test_features_channel_detection.py` — 9 new unit tests cover real-only, LF-only, union, pending LF (via `lf_*_channel_index` and via `label_free_models`), pending real, empty sources, and display-name resolution
- [x] `pytest -m unit` — 2661 passed, 1 pre-existing GPU-env failure unrelated to this PR (`test_lf_trt_engine_thread_safety`)
- [x] `ruff check bfs2/ tests/` — clean
- [x] `mypy bfs2/` — clean
- [x] Streamlit app starts cleanly; helpers exercised against on-disk fixtures and return the expected `[0,1,2,3,4]` union with display names `['DAPI', 'GFP', 'Cy5', 'Label-Free Nuclei (C3)', 'Label-Free Cell (C4)']`
- [ ] Manual UI verification: load a project with both `FixedOffsetCorrected_Crop` and `LabelFree_Crop`; confirm new LF checkboxes appear, run feature extraction, verify CSV contains LF channel columns

🤖 Generated with [Claude Code](https://claude.com/claude-code)

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->
## Summary by CodeRabbit

* **New Features**
  * Channel selection now auto-detects available channels from preprocessing TIFFs instead of assuming a contiguous range
  * Added label-free (virtual) channel detection with distinct display names for nuclei/cell virtual indices
  * Shows an instructional message when no channels are detected, explaining TIFF _C<index>_ naming

* **Tests**
  * Added comprehensive tests for channel index detection and display-name resolution

[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/240)
<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Reviews on personal PR

### COMMENTED — @coderabbitai[bot] (2026-05-12T20:16:48Z)

**Actionable comments posted: 3**

> [!CAUTION]
> Some comments are outside the diff and can’t be posted inline due to platform limitations.
> 
> 
> 
> <details>
> <summary>⚠️ Outside diff range comments (1)</summary><blockquote>
> 
> <details>
> <summary>bfs2/ui/streamlit_app/pages/features.py (1)</summary><blockquote>
> 
> `1262-1267`: _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Clear persisted channel params when nothing is selected.**
> 
> When no channel is checked, the UI warns but retains previous `feat_selected_channels` and `feat_selected_channel_indices`. A subsequent run can use stale selections.
> 
>  
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
>              if not selected_channels:
>                  st.warning("Select at least one channel")
> +                set_param("feat_selected_channels", "", save=True)
> +                set_param("feat_selected_channel_indices", "", save=True)
>              else:
>                  set_param("feat_selected_channels", ",".join(selected_channels), save=True)
>                  set_param("feat_selected_channel_indices", ",".join(selected_channel_indices), save=True)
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
> In `@bfs2/ui/streamlit_app/pages/features.py` around lines 1262 - 1267, When
> selected_channels is empty the code currently only warns and leaves persisted
> params stale; update the else branch handling so that when not selected (i.e.,
> if not selected_channels) you clear the persisted values by calling set_param
> for "feat_selected_channels" and "feat_selected_channel_indices" with empty
> values (or remove them) and save=True. Locate the block that checks
> selected_channels and modify the branch to both show the st.warning and call
> set_param("feat_selected_channels", "", save=True) and
> set_param("feat_selected_channel_indices", "", save=True) so no stale selections
> remain.
> ```
> 
> </details>
> 
> </blockquote></details>
> 
> </blockquote></details>

<details>
<summary>🧹 Nitpick comments (2)</summary><blockquote>

<details>
<summary>tests/test_classification_page_perf.py (1)</summary><blockquote>

`16-73`: _⚡ Quick win_

**Add brief docstrings to each test for guideline compliance.**

The tests are useful and correctly marked, but each test function is missing the required “what this verifies” docstring.

 

<details>
<summary>Proposed update</summary>

```diff
 `@pytest.mark.unit`
 def test_file_mtime_returns_stat_mtime_ns(tmp_path: Path):
+    """Verify _file_mtime returns nanosecond mtime for existing files."""
     from bfs2.ui.streamlit_app.pages.classification import _file_mtime
@@
 `@pytest.mark.unit`
 def test_file_mtime_missing_file_returns_zero(tmp_path: Path):
+    """Verify _file_mtime returns 0 when the target file is missing."""
     from bfs2.ui.streamlit_app.pages.classification import _file_mtime
@@
 `@pytest.mark.unit`
 def test_load_features_preview_csv(tmp_path: Path):
+    """Verify CSV preview helper returns row count, columns, and 3-row head."""
     from bfs2.ui.streamlit_app.pages.classification import _file_mtime, _load_features_preview
@@
 `@pytest.mark.unit`
 def test_load_features_preview_parquet(tmp_path: Path):
+    """Verify Parquet preview helper returns row count, columns, and 3-row head."""
     pytest.importorskip("pyarrow")
@@
 `@pytest.mark.unit`
 def test_read_model_bytes_returns_file_contents(tmp_path: Path):
+    """Verify model-byte helper returns exact file bytes."""
     from bfs2.ui.streamlit_app.pages.classification import _file_mtime, _read_model_bytes
```
</details>

As per coding guidelines, `tests/**/*.py`: “Use test naming convention `test_<function>_<scenario>_<outcome>()` with docstring describing what the test verifies”.

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@tests/test_classification_page_perf.py` around lines 16 - 73, Each test is
missing the required one-line docstring describing what it verifies; add a
concise docstring to each test function (e.g.,
test_file_mtime_returns_stat_mtime_ns,
test_file_mtime_missing_file_returns_zero, test_load_features_preview_csv,
test_load_features_preview_parquet, test_read_model_bytes_returns_file_contents)
that summarizes the behavior being asserted (what, under which scenario,
expected outcome). Edit each test's definition to include a short string literal
directly under the def line following the project's docstring guideline.
```

</details>

</blockquote></details>
<details>
<summary>tests/test_features_channel_detection.py (1)</summary><blockquote>

`24-155`: _⚡ Quick win_

**Align test names/docstrings with repository test conventions.**

Coverage is strong, but these tests should include per-test docstrings and explicit outcome suffixes in function names to match the required pattern.

 

As per coding guidelines, "Use test naming convention `test_<function>_<scenario>_<outcome>()` with docstring describing what the test verifies".

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@tests/test_features_channel_detection.py` around lines 24 - 155, The tests
use names like test_detect_channel_indices_real_only and lack docstrings; rename
each to follow the convention test_<function>_<scenario>_<outcome> (e.g.,
test_detect_channel_indices_real_only_should_return_real_indices) and add a
one-line docstring at the top of each test describing what it verifies; update
all tests referenced (test_detect_channel_indices_real_only,
test_detect_channel_indices_label_free_only, test_detect_channel_indices_union,
test_detect_channel_indices_pending_lf_uses_param_indices,
test_detect_channel_indices_pending_lf_uses_model_default,
test_detect_channel_indices_pending_real,
test_detect_channel_indices_empty_sources,
test_resolve_channel_display_name_real,
test_resolve_channel_display_name_label_free) to follow the naming pattern and
include concise docstrings.
```

</details>

</blockquote></details>

</blockquote></details>

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Inline comments:
In `@bfs2/ui/streamlit_app/pages/features.py`:
- Around line 191-199: _resolve_channel_display_name currently only uses
explicit lf_nuclei_channel_index/lf_cell_channel_index from get_param, so
label-free indices provided via the label_free_models fallback are ignored;
update _resolve_channel_display_name to first try the explicit lf_* params and,
if empty, read label_free_models = get_param(params, "label_free_models", {})
and extract nuclei/cell indices from that structure (e.g.,
label_free_models.get("nuclei") and label_free_models.get("cell")), normalize to
strings, validate with isdigit(), and then match idx (same comparison logic) to
return "Label-Free Nuclei (C{idx})" / "Label-Free Cell (C{idx})"; keep the final
fallback to get_param(params, f"ch{idx}_name", f"Channel {idx}") and ensure no
type errors when label_free_models is missing or not a dict.
- Around line 175-176: The channel discovery loop only searches for "*.tif" and
thus misses files ending with ".tiff"; update the search in the loop that
iterates over source_dir.rglob("*.tif") (and the tif_file handling/variable) to
include ".tiff" as well — e.g., call rglob for both patterns or use a single
pattern like "*.tif*" or filter by tif_file.suffix.lower() in the loop before
applying _CHANNEL_FILENAME_RE.search(tif_file.name) so both .tif and .tiff
filenames are matched.
- Around line 153-167: The function _lf_pending_indices currently backfills
label_free_models only when neither lf_nuclei_channel_index nor
lf_cell_channel_index is provided, causing one virtual channel to be dropped if
the other was set; change the logic to always parse explicit indices from params
(lf_nuclei_channel_index, lf_cell_channel_index) into the pending set, then
parse label_free_models and for each model ("nuclei" -> channel_count, "cell" ->
channel_count + 1) add its virtual channel to pending if it's not already
present — i.e., replace the "if not pending" gating with per-model adds so
explicitly provided indices are preserved and missing channels from
label_free_models are backfilled in _lf_pending_indices.

---

Outside diff comments:
In `@bfs2/ui/streamlit_app/pages/features.py`:
- Around line 1262-1267: When selected_channels is empty the code currently only
warns and leaves persisted params stale; update the else branch handling so that
when not selected (i.e., if not selected_channels) you clear the persisted
values by calling set_param for "feat_selected_channels" and
"feat_selected_channel_indices" with empty values (or remove them) and
save=True. Locate the block that checks selected_channels and modify the branch
to both show the st.warning and call set_param("feat_selected_channels", "",
save=True) and set_param("feat_selected_channel_indices", "", save=True) so no
stale selections remain.

---

Nitpick comments:
In `@tests/test_classification_page_perf.py`:
- Around line 16-73: Each test is missing the required one-line docstring
describing what it verifies; add a concise docstring to each test function
(e.g., test_file_mtime_returns_stat_mtime_ns,
test_file_mtime_missing_file_returns_zero, test_load_features_preview_csv,
test_load_features_preview_parquet, test_read_model_bytes_returns_file_contents)
that summarizes the behavior being asserted (what, under which scenario,
expected outcome). Edit each test's definition to include a short string literal
directly under the def line following the project's docstring guideline.

In `@tests/test_features_channel_detection.py`:
- Around line 24-155: The tests use names like
test_detect_channel_indices_real_only and lack docstrings; rename each to follow
the convention test_<function>_<scenario>_<outcome> (e.g.,
test_detect_channel_indices_real_only_should_return_real_indices) and add a
one-line docstring at the top of each test describing what it verifies; update
all tests referenced (test_detect_channel_indices_real_only,
test_detect_channel_indices_label_free_only, test_detect_channel_indices_union,
test_detect_channel_indices_pending_lf_uses_param_indices,
test_detect_channel_indices_pending_lf_uses_model_default,
test_detect_channel_indices_pending_real,
test_detect_channel_indices_empty_sources,
test_resolve_channel_display_name_real,
test_resolve_channel_display_name_label_free) to follow the naming pattern and
include concise docstrings.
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

**Run ID**: `da698c01-54e5-4888-b456-7fa057df6582`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 4c35a3c045c52a551f41cee8f146bc099348bd0e and 92a47013b7b1860955454a731b32da2a8e2c6298.

</details>

<details>
<summary>📒 Files selected for processing (5)</summary>

* `bfs2/ui/streamlit_app/pages/classification.py`
* `bfs2/ui/streamlit_app/pages/features.py`
* `bfs2/ui/streamlit_app/pages/visualize.py`
* `tests/test_classification_page_perf.py`
* `tests/test_features_channel_detection.py`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

### COMMENTED — @coderabbitai[bot] (2026-05-12T20:52:48Z)

**Actionable comments posted: 2**

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Inline comments:
In `@tests/test_features_channel_detection.py`:
- Line 23: Replace the pytest markers that label filesystem-based tests as unit
tests with integration markers: change each occurrence of the `@pytest.mark.unit`
decorator in tests/test_features_channel_detection.py to
`@pytest.mark.integration` for all tests that perform disk I/O (the decorator
lines at the indicated occurrences), ensuring every test that uses
tmp_path/_make_tif (and the decorator instances mentioned) is reclassified to
`@pytest.mark.integration` so they match the project testing guidelines.
- Line 24: Add a brief docstring to each test function in
tests/test_features_channel_detection.py (starting with
test_detect_channel_indices_real_only and the other test_* functions referenced)
that succinctly states what behavior is being verified and the expected outcome;
update the docstring for test_detect_channel_indices_real_only to describe that
it verifies detection of channel indices when only real channels are present and
similarly add short descriptions to the other test_* functions to follow the
project convention test_<function>_<scenario>_<outcome>().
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

**Run ID**: `401bdfc2-1ef9-4a2c-9282-e39b56889d8d`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 92a47013b7b1860955454a731b32da2a8e2c6298 and 9364ba82e88598a8cea84325630a7f65f20616b4.

</details>

<details>
<summary>📒 Files selected for processing (2)</summary>

* `bfs2/ui/streamlit_app/pages/features.py`
* `tests/test_features_channel_detection.py`

</details>

<details>
<summary>🚧 Files skipped from review as they are similar to previous changes (1)</summary>

* bfs2/ui/streamlit_app/pages/features.py

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

### COMMENTED — @derekthirstrup (2026-05-12T21:36:59Z)

_(no review body)_

### COMMENTED — @coderabbitai[bot] (2026-05-12T21:37:21Z)

_(no review body)_

---

## Inline review comments

**`bfs2/ui/streamlit_app/pages/features.py` L167** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Partial LF config drops one virtual channel.**
> 
> If only one of `lf_nuclei_channel_index` / `lf_cell_channel_index` is set, the other channel is never backfilled from `label_free_models`. This can silently hide an expected LF channel.
> 
>  
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
>      def _lf_pending_indices() -> set[int]:
>          pending: set[int] = set()
>          lf_nuclei = str(get_param(params, "lf_nuclei_channel_index", "") or "").strip()
>          lf_cell = str(get_param(params, "lf_cell_channel_index", "") or "").strip()
> +        models = str(get_param(params, "label_free_models", "nuclei") or "").lower()
> +
>          if lf_nuclei.isdigit():
>              pending.add(int(lf_nuclei))
> +        elif "nuclei" in models:
> +            pending.add(channel_count)
> +
>          if lf_cell.isdigit():
>              pending.add(int(lf_cell))
> -        if not pending:
> -            models = str(get_param(params, "label_free_models", "nuclei") or "").lower()
> -            if "nuclei" in models:
> -                pending.add(channel_count)
> -            if "cell" in models:
> -                pending.add(channel_count + 1)
> +        elif "cell" in models:
> +            pending.add(channel_count + 1)
>          return pending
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
> In `@bfs2/ui/streamlit_app/pages/features.py` around lines 153 - 167, The function
> _lf_pending_indices currently backfills label_free_models only when neither
> lf_nuclei_channel_index nor lf_cell_channel_index is provided, causing one
> virtual channel to be dropped if the other was set; change the logic to always
> parse explicit indices from params (lf_nuclei_channel_index,
> lf_cell_channel_index) into the pending set, then parse label_free_models and
> for each model ("nuclei" -> channel_count, "cell" -> channel_count + 1) add its
> virtual channel to pending if it's not already present — i.e., replace the "if
> not pending" gating with per-model adds so explicitly provided indices are
> preserved and missing channels from label_free_models are backfilled in
> _lf_pending_indices.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commits ad42f0a to 18a2d74

**`bfs2/ui/streamlit_app/pages/features.py` L176** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Detection ignores `.tiff` files.**
> 
> Channel discovery scans only `*.tif`; projects with `*.tiff` will under-detect and show incomplete channel options.
> 
>  
> 
> <details>
> <summary>Suggested fix</summary>
> 
> ```diff
> -            for tif_file in source_dir.rglob("*.tif"):
> -                match = _CHANNEL_FILENAME_RE.search(tif_file.name)
> -                if match:
> -                    found.add(int(match.group(1)))
> +            for pattern in ("*.tif", "*.tiff"):
> +                for tif_file in source_dir.rglob(pattern):
> +                    match = _CHANNEL_FILENAME_RE.search(tif_file.name)
> +                    if match:
> +                        found.add(int(match.group(1)))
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
> In `@bfs2/ui/streamlit_app/pages/features.py` around lines 175 - 176, The channel
> discovery loop only searches for "*.tif" and thus misses files ending with
> ".tiff"; update the search in the loop that iterates over
> source_dir.rglob("*.tif") (and the tif_file handling/variable) to include
> ".tiff" as well — e.g., call rglob for both patterns or use a single pattern
> like "*.tif*" or filter by tif_file.suffix.lower() in the loop before applying
> _CHANNEL_FILENAME_RE.search(tif_file.name) so both .tif and .tiff filenames are
> matched.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commits ad42f0a to 9364ba8

**`bfs2/ui/streamlit_app/pages/features.py` L228** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **LF display names are lost when LF indices come from model defaults.**
> 
> `_resolve_channel_display_name` only recognizes explicit `lf_*_channel_index` params. When indices were inferred via `label_free_models` fallback, LF channels render as generic `Channel N`.
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/ui/streamlit_app/pages/features.py` around lines 191 - 199,
> _resolve_channel_display_name currently only uses explicit
> lf_nuclei_channel_index/lf_cell_channel_index from get_param, so label-free
> indices provided via the label_free_models fallback are ignored; update
> _resolve_channel_display_name to first try the explicit lf_* params and, if
> empty, read label_free_models = get_param(params, "label_free_models", {}) and
> extract nuclei/cell indices from that structure (e.g.,
> label_free_models.get("nuclei") and label_free_models.get("cell")), normalize to
> strings, validate with isdigit(), and then match idx (same comparison logic) to
> return "Label-Free Nuclei (C{idx})" / "Label-Free Cell (C{idx})"; keep the final
> fallback to get_param(params, f"ch{idx}_name", f"Channel {idx}") and ensure no
> type errors when label_free_models is missing or not a dict.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commits ad42f0a to 9364ba8

**`tests/test_features_channel_detection.py` L23** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Reclassify filesystem-based tests from `unit` to `integration`.**
> 
> These tests perform disk I/O via `tmp_path` / `_make_tif` (for example, Line 18–20), so they don’t match the project’s `unit` criteria. Please switch these decorators to `@pytest.mark.integration`.
> 
>  
> 
> As per coding guidelines, "`tests/**/*.py`: Use `@pytest.mark.unit` for fast tests (<1s, no I/O, no GPU), `@pytest.mark.integration` for multi-component tests".
> 
> 
> Also applies to: 40-40, 57-57, 78-78, 96-96, 111-111, 125-125, 157-157, 170-170
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@tests/test_features_channel_detection.py` at line 23, Replace the pytest
> markers that label filesystem-based tests as unit tests with integration
> markers: change each occurrence of the `@pytest.mark.unit` decorator in
> tests/test_features_channel_detection.py to `@pytest.mark.integration` for all
> tests that perform disk I/O (the decorator lines at the indicated occurrences),
> ensuring every test that uses tmp_path/_make_tif (and the decorator instances
> mentioned) is reclassified to `@pytest.mark.integration` so they match the project
> testing guidelines.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated reply by CodeRabbit -->

**`tests/test_features_channel_detection.py` L24** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Add missing test docstrings for verification intent.**
> 
> These test functions currently lack docstrings. Add a brief docstring to each describing what behavior is being verified.
> 
>  
> 
> As per coding guidelines, "`tests/**/*.py`: Use test naming convention `test_<function>_<scenario>_<outcome>()` with docstring describing what the test verifies".
> 
> 
> Also applies to: 41-41, 58-58, 79-79, 97-97, 112-112, 126-126, 133-133, 143-143
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@tests/test_features_channel_detection.py` at line 24, Add a brief docstring
> to each test function in tests/test_features_channel_detection.py (starting with
> test_detect_channel_indices_real_only and the other test_* functions referenced)
> that succinctly states what behavior is being verified and the expected outcome;
> update the docstring for test_detect_channel_indices_real_only to describe that
> it verifies detection of channel indices when only real channels are present and
> similarly add short descriptions to the other test_* functions to follow the
> project convention test_<function>_<scenario>_<outcome>().
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit 4ea8fb8

**`tests/test_features_channel_detection.py` L23** — @derekthirstrup:

> Dismissing this finding.
> 
> CLAUDE.md's "no I/O" guidance for `@pytest.mark.unit` is intended to exclude **slow** I/O (real datasets, network, GPU bus), not tmp-path scaffolding. These tests write zero-byte placeholder files via `Path.write_bytes(b"")` and exercise pure-Python logic — the whole module runs in <100ms.
> 
> This follows existing precedent in the codebase:
> - `tests/unit/test_model_discovery.py` — uses `tmp_path` + `monkeypatch.chdir` extensively, all marked `@pytest.mark.unit`
> - `tests/test_classification_page_perf.py` (PR #239) — uses `tmp_path` with `pd.read_csv` / `pd.read_parquet`, marked `@pytest.mark.unit`
> 
> Reclassifying these to `integration` while leaving the precedent alone would create inconsistency without speeding up CI.

**`tests/test_features_channel_detection.py` L23** — @coderabbitai[bot]:

> `@derekthirstrup`, understood — thanks for the clarification and for pointing to the existing precedent. The project's `@pytest.mark.unit` convention excludes slow/external I/O (real datasets, network, GPU), not lightweight `tmp_path` scaffolding with zero-byte files. Keeping these as `@pytest.mark.unit` is consistent with `tests/unit/test_model_discovery.py` and `tests/test_classification_page_perf.py`.
> 
> ---
> 
> <details>
> <summary>✏️ Learnings added</summary>
> 
> ```
> Learnt from: derekthirstrup
> Repo: derekthirstrup/BFS PR: 240
> File: tests/test_features_channel_detection.py:23-23
> Timestamp: 2026-05-12T21:37:14.376Z
> Learning: In this codebase (BFS / bfs2), `pytest.mark.unit` tests MAY use `tmp_path` and `Path.write_bytes(b"")` (zero-byte placeholder files) for filesystem scaffolding. The "no I/O" criterion only excludes slow/external I/O such as real datasets, network calls, or GPU bus access. This follows the established precedent in `tests/unit/test_model_discovery.py` (uses `tmp_path` + `monkeypatch.chdir`) and `tests/test_classification_page_perf.py` (uses `tmp_path` with pandas reads). Do NOT flag such tests for reclassification to `pytest.mark.integration`.
> ```
> 
> > Note: Learnings are effective only in the context of similar code segments. To apply general coding guidelines, please configure [review instructions](https://docs.coderabbit.ai/guides/review-instructions). You can manage existing learnings in the [app](https://app.coderabbit.ai/learnings).
> 
> </details>
> 
> 
> 
> <!-- This is an auto-generated reply by CodeRabbit -->

---

## Conversation

**@coderabbitai[bot]** (2026-05-12T20:13:50Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
No actionable comments were generated in the recent review. 🎉

<details>
<summary>ℹ️ Recent review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `cdf1bacd-c579-4457-bb5e-b91b53491700`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 9364ba82e88598a8cea84325630a7f65f20616b4 and 4ea8fb80af0abf32c13f9db98af3a5e4cbca3a0b.

</details>

<details>
<summary>📒 Files selected for processing (1)</summary>

* `tests/test_features_channel_detection.py`

</details>

<details>
<summary>🚧 Files skipped from review as they are similar to previous changes (1)</summary>

* tests/test_features_channel_detection.py

</details>

</details>

---


<!-- walkthrough_start -->

## Walkthrough

Adds regex-based channel-index detection and LF-index resolution, integrates detected indices into the features page channel-selection UI (checkboxes per detected index), and adds unit tests covering detection, fallback logic, and display-name resolution.

## Changes

**Channel Detection and UI Integration**

|Layer / File(s)|Summary|
|---|---|
|**Channel-index detection helpers and regex pattern** <br> `bfs2/ui/streamlit_app/pages/features.py`|Adds `import re` and `_CHANNEL_FILENAME_RE`; implements `_resolve_lf_channel_indices`, `_detect_channel_indices`, and `_resolve_channel_display_name` to extract real and label-free virtual indices from TIFF filenames and parameters.|
|**Features page channel selection UI updates** <br> `bfs2/ui/streamlit_app/pages/features.py`|Computes `detected_indices` as the sorted union once; parses `feat_selected_channel_indices` as an explicit set with fallback to detected union; renders one checkbox per detected index using `_resolve_channel_display_name`; shows an informational prompt when no indices are detected.|
|**Unit tests for channel-index detection helpers** <br> `tests/test_features_channel_detection.py`|Adds tests for real-only and label-free-only detection, union across sources, fallback behavior when directories are missing (explicit LF params or model defaults, real fallback to range), empty sources, `.tif/.tiff` support, partial LF configs, display-name resolution, and direct `_resolve_lf_channel_indices` tests.|

## Sequence Diagram(s)

```mermaid
sequenceDiagram
  participant StreamlitUI as Streamlit UI
  participant Detect as _detect_channel_indices
  participant FS as Preprocessing filesystem
  StreamlitUI->>Detect: request indices (sources, params)
  Detect->>FS: list TIFFs in source output dirs
  FS-->>Detect: filenames (_C<n>_*.tif/.tiff)
  Detect->>Detect: parse indices via regex, resolve LF indices
  Detect-->>StreamlitUI: sorted union of detected indices
  StreamlitUI->>StreamlitUI: render checkboxes with display names
```

## Estimated code review effort

🎯 3 (Moderate) | ⏱️ ~25 minutes

## Possibly related PRs

- [derekthirstrup/BFS#123](https://github.com/AllenCell/biofile-segmentation/pull/123): Both PRs modify and add filename-based channel-detection logic (parsing C<index> from TIFF names and utilities to detect per-channel files).

<!-- walkthrough_end -->

<!-- pre_merge_checks_walkthrough_start -->

<details>
<summary>🚥 Pre-merge checks | ✅ 4 | ❌ 1</summary>

### ❌ Failed checks (1 warning)

|     Check name    | Status     | Explanation                                                                                                                                                                                                                                                                                           | Resolution                                                                                                                                                                                                                     |
| :---------------: | :--------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Description check | ⚠️ Warning | The PR description is comprehensive with clear summary, detailed bug explanation, test plan, and implementation details. However, it does not follow the template structure with required sections like 'Type of Change', 'Testing' checklist, 'Code Quality' checklist, and other standard sections. | Restructure the description to follow the provided template, including Type of Change checkboxes, Testing section with coverage metrics, Code Quality checklist, and other required sections for consistency and completeness. |

<details>
<summary>✅ Passed checks (4 passed)</summary>

|         Check name         | Status   | Explanation                                                                                                                                                            |
| :------------------------: | :------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|         Title check        | ✅ Passed | The title clearly and specifically describes the main change: exposing label-free channels in the Features page selector, which matches the core objective of this PR. |
|     Docstring Coverage     | ✅ Passed | Docstring coverage is 83.78% which is sufficient. The required threshold is 80.00%.                                                                                    |
|     Linked Issues check    | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                               |
| Out of Scope Changes check | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                               |

</details>

<sub>✏️ Tip: You can configure your own custom pre-merge checks in the settings.</sub>

</details>

<!-- pre_merge_checks_walkthrough_end -->

<!-- finishing_touch_checkbox_start -->

<details>
<summary>✨ Finishing Touches</summary>

<details>
<summary>📝 Generate docstrings</summary>

- [ ] <!-- {"checkboxId": "7962f53c-55bc-4827-bfbf-6a18da830691"} --> Create stacked PR
- [ ] <!-- {"checkboxId": "3e1879ae-f29b-4d0d-8e06-d12b7ba33d98"} --> Commit on current branch

</details>

</details>

<!-- finishing_touch_checkbox_end -->

<!-- tips_start -->

---




<sub>Comment `@coderabbitai help` to get the list of available commands and usage tips.</sub>

<!-- tips_end -->

<!-- internal state start -->


<!-- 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= -->

<!-- internal state end -->

**@codecov[bot]** (2026-05-12T20:20:46Z):

## [Codecov](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/240?dropdown=coverage&src=pr&el=h1&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) Report
:white_check_mark: All modified and coverable lines are covered by tests.

[![Impacted file tree graph](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/240/graphs/tree.svg?width=650&height=150&src=pr&token=SLXZGWKD1P&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/240?src=pr&el=tree&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)

```diff
@@            Coverage Diff             @@
##             main     #240      +/-   ##
==========================================
+ Coverage   41.38%   46.87%   +5.48%     
==========================================
  Files         103      114      +11     
  Lines       33596    37564    +3968     
==========================================
+ Hits        13904    17608    +3704     
- Misses      19692    19956     +264     
```

| [Flag](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/240/flags?src=pr&el=flags&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | Coverage Δ | |
|---|---|---|
| [unittests](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/240/flags?src=pr&el=flag&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | `46.87% <ø> (+5.48%)` | :arrow_up: |

Flags with carried forward coverage won't be shown. [Click here](https://docs.codecov.io/docs/carryforward-flags?utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup#carryforward-flags-in-the-pull-request-comment) to find out more.
[see 17 files with indirect coverage changes](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/240/indirect-changes?src=pr&el=tree-more&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)
<details><summary> :rocket: New features to boost your workflow: </summary>

- :snowflake: [Test Analytics](https://docs.codecov.com/docs/test-analytics): Detect flaky tests, report on failures, and find test suite problems.
</details>
