## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/239
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-12T20:46:39Z
- **Merge commit:** `99703e1f1f23b6739e289b07032b0c62a2a632d4`

---

## Original PR description

## Summary
- Toggling widgets like **Template Source** on the Classification and Visualization pages was slow (multi-second) on large projects. Root cause: `st.tabs()` re-executes every tab body on every rerun, so unrelated `rglob("*.tif")` walks and full-file reads ran on every widget interaction.
- `scan_image_directories` / `scan_mask_directories` (both pages) and `scan_prediction_files` (classification) now use `@st.cache_data(ttl=10, show_spinner=False)`. 10-second TTL keeps newly written files discoverable while making widget toggles effectively instant.
- Classification → Training Data: the "Debug: Sample Data" expander used to call `pd.read_parquet/csv` of the full features file on every rerun (Streamlit runs expander bodies even when collapsed). Gated behind a Show/Hide button and cached by `(path, mtime)`.
- Classification → Model Management: the model pickle was `f.read()`-ed into memory on every rerun just to populate `st.download_button`. Now cached by `(path, mtime)`.

## Test plan
- [x] `pytest tests/test_classification/ tests/test_classification_page_perf.py tests/test_visualization/` — 267 passed, 3 skipped (pre-existing Qt skips)
- [x] `ruff check bfs2/ui/streamlit_app/pages/{classification,visualize}.py` — clean
- [x] New unit tests in `tests/test_classification_page_perf.py` cover `_file_mtime`, `_load_features_preview` (CSV + Parquet), and `_read_model_bytes`
- [ ] Manual verify: open the Streamlit app on a large project, toggle Template Source on the Classification → Annotation Template tab and on the Visualization → Napari Viewer tab; confirm the toggle is near-instant on the second-and-later toggle (first toggle warms the 10s cache)

🤖 Generated with [Claude Code](https://claude.com/claude-code)

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->
## Summary by CodeRabbit

* **New Features**
  * Show/Hide button added to Training Data tab to load a small sample preview on demand.

* **Performance**
  * Caching added to directory scans, prediction discovery, sample previews, and model loading to reduce repeated reloading and improve UI responsiveness.

* **Tests**
  * New tests covering file mtime, feature previews (CSV/Parquet), and model byte loading.

[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/239)
<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Reviews on personal PR

### COMMENTED — @coderabbitai[bot] (2026-05-12T19:58:10Z)

**Actionable comments posted: 2**

<details>
<summary>🧹 Nitpick comments (1)</summary><blockquote>

<details>
<summary>tests/test_classification_page_perf.py (1)</summary><blockquote>

`16-70`: _⚡ Quick win_

**Add short docstrings to each test function.**

These tests are useful, but they currently miss per-test docstrings required by repo test conventions.

 

As per coding guidelines, "Use test naming convention `test_<function>_<scenario>_<outcome>()` with docstring describing what the test verifies".

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@tests/test_classification_page_perf.py` around lines 16 - 70, Add a one-line
docstring to each test function (test_file_mtime_returns_stat_mtime,
test_file_mtime_missing_file_returns_zero, test_load_features_preview_csv,
test_load_features_preview_parquet, test_read_model_bytes_returns_file_contents)
that succinctly describes what the test verifies according to the repo
convention (use the test_<function>_<scenario>_<outcome>() naming and a short
triple-quoted string as the first statement in the function). Ensure each
docstring is a single clear sentence (e.g., "Verify _file_mtime returns
stat().st_mtime for existing files.") placed immediately under the def line for
each test.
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
In `@bfs2/ui/streamlit_app/pages/classification.py`:
- Around line 954-956: Replace direct accesses to
st.session_state["cls_sample_data_visible"] in the button handler and subsequent
visibility check with the centralized state helpers: call init_state() if
needed, read the current value with get_state("cls_sample_data_visible") and
update it via set_state("cls_sample_data_visible", new_value) when the "Show /
Hide Sample Data" button (key "cls_toggle_sample_data") is clicked; also replace
the subsequent st.session_state.get("cls_sample_data_visible") check with
get_state("cls_sample_data_visible") so the component uses the shared state
utilities from bfs2/ui/streamlit_app/state.py.
- Around line 309-337: The cache key currently ignores the underscored `_mtime`
parameter causing stale reads; change `_file_mtime` to return the file's
nanosecond mtime (use Path(path_str).stat().st_mtime_ns and return an int) and
rename the second parameter on both cached functions from `_mtime` to `mtime_ns`
(type int) so Streamlit includes it in the `st.cache_data` key; update the
docstrings/comments for `_load_features_preview` and `_read_model_bytes` to
reflect the new `mtime_ns` nanosecond-int parameter name and ensure callers pass
the new value.

---

Nitpick comments:
In `@tests/test_classification_page_perf.py`:
- Around line 16-70: Add a one-line docstring to each test function
(test_file_mtime_returns_stat_mtime, test_file_mtime_missing_file_returns_zero,
test_load_features_preview_csv, test_load_features_preview_parquet,
test_read_model_bytes_returns_file_contents) that succinctly describes what the
test verifies according to the repo convention (use the
test_<function>_<scenario>_<outcome>() naming and a short triple-quoted string
as the first statement in the function). Ensure each docstring is a single clear
sentence (e.g., "Verify _file_mtime returns stat().st_mtime for existing
files.") placed immediately under the def line for each test.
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

**Run ID**: `1c085a6d-6212-4462-b415-24d196dea9a4`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 4c35a3c045c52a551f41cee8f146bc099348bd0e and 5a2183a689002dd29d8e21fe73907459eaded8a0.

</details>

<details>
<summary>📒 Files selected for processing (3)</summary>

* `bfs2/ui/streamlit_app/pages/classification.py`
* `bfs2/ui/streamlit_app/pages/visualize.py`
* `tests/test_classification_page_perf.py`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

### COMMENTED — @derekthirstrup (2026-05-12T20:08:07Z)

_(no review body)_

### COMMENTED — @derekthirstrup (2026-05-12T20:08:08Z)

_(no review body)_

### COMMENTED — @coderabbitai[bot] (2026-05-12T20:08:26Z)

_(no review body)_

### COMMENTED — @coderabbitai[bot] (2026-05-12T20:08:26Z)

_(no review body)_

---

## Inline review comments

**`bfs2/ui/streamlit_app/pages/classification.py` L337** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> <details>
> <summary>🧩 Analysis chain</summary>
> 
> 🌐 Web query:
> 
> `In Streamlit 1.54.0, are st.cache_data function arguments prefixed with "_" excluded from cache-key hashing?`
> 
> 💡 Result:
> 
> Yes. In Streamlit’s st.cache_data, any cached function parameter whose name begins with “_” is not included in the cache-key hashing: “Any parameter whose name begins with _ will not be hashed.” [1][2] However, this does not mean Streamlit compares those underscored arguments when deciding a cache hit; it uses only the other (non-underscored) parameters. As a result, even if the underscored argument value changes, Streamlit can still return the cached result as long as all other arguments match. [2][3]
> 
> Citations:
> 
> - 1: https://docs.streamlit.io/1.46.0/develop/api-reference/caching-and-state/st.cache_data
> - 2: https://docs.streamlit.io/develop/concepts/architecture/caching
> - 3: https://dev.to/frr149/why-99-of-what-you-send-to-claude-is-already-cached-mb9
> 
> ---
> 
> 
> 
> </details>
> 
> **Cache invalidation is currently broken because `_mtime` is excluded from the cache key.**
> 
> On Lines 317 and 331, the `_mtime` parameter won't participate in `st.cache_data` hashing because Streamlit excludes any parameter whose name begins with an underscore. File edits to the same path serve stale preview/model bytes until TTL expiry (60 seconds), despite the intention to invalidate the cache whenever the file changes.
> 
> Rename the parameter to remove the underscore prefix (e.g., `mtime_ns`) so it participates in cache-key computation. Also use `st_mtime_ns` for nanosecond precision instead of floating-point `st_mtime`.
> 
> <details>
> <summary>🔧 Proposed fix</summary>
> 
> ```diff
> -def _file_mtime(path_str: str) -> float:
> +def _file_mtime(path_str: str) -> int:
>      try:
> -        return Path(path_str).stat().st_mtime
> +        return Path(path_str).stat().st_mtime_ns
>      except OSError:
> -        return 0.0
> +        return 0
>  
>  `@st.cache_data`(ttl=60, show_spinner=False)
> -def _load_features_preview(path_str: str, _mtime: float) -> tuple[int, list[str], pd.DataFrame]:
> +def _load_features_preview(path_str: str, mtime_ns: int) -> tuple[int, list[str], pd.DataFrame]:
>  
>  `@st.cache_data`(ttl=60, show_spinner=False)
> -def _read_model_bytes(path_str: str, _mtime: float) -> bytes:
> +def _read_model_bytes(path_str: str, mtime_ns: int) -> bytes:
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
> In `@bfs2/ui/streamlit_app/pages/classification.py` around lines 309 - 337, The
> cache key currently ignores the underscored `_mtime` parameter causing stale
> reads; change `_file_mtime` to return the file's nanosecond mtime (use
> Path(path_str).stat().st_mtime_ns and return an int) and rename the second
> parameter on both cached functions from `_mtime` to `mtime_ns` (type int) so
> Streamlit includes it in the `st.cache_data` key; update the docstrings/comments
> for `_load_features_preview` and `_read_model_bytes` to reflect the new
> `mtime_ns` nanosecond-int parameter name and ensure callers pass the new value.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated reply by CodeRabbit -->
> 
> ✅ Confirmed as addressed by @derekthirstrup
> 
> <!-- This is an auto-generated comment by CodeRabbit -->

**`bfs2/ui/streamlit_app/pages/classification.py` L956** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Use centralized state helpers instead of direct `st.session_state` mutation.**
> 
> Line 955 introduces direct session-state writes. This should go through shared state utilities to keep behavior consistent with reset/init flows.
> 
>  
> 
> <details>
> <summary>🔧 Proposed fix</summary>
> 
> ```diff
>          if st.button("Show / Hide Sample Data", key="cls_toggle_sample_data"):
> -            st.session_state["cls_sample_data_visible"] = not st.session_state.get("cls_sample_data_visible", False)
> -        if st.session_state.get("cls_sample_data_visible"):
> +            set_state("cls_sample_data_visible", not bool(get_state("cls_sample_data_visible", False)))
> +        if bool(get_state("cls_sample_data_visible", False)):
> ```
> </details>
> 
> As per coding guidelines, "Use centralized Streamlit state management functions: `init_state()`, `get_state()`, `set_state()`, `reset_state()` from `bfs2/ui/streamlit_app/state.py` - do not use direct `st.session_state` access".
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/ui/streamlit_app/pages/classification.py` around lines 954 - 956,
> Replace direct accesses to st.session_state["cls_sample_data_visible"] in the
> button handler and subsequent visibility check with the centralized state
> helpers: call init_state() if needed, read the current value with
> get_state("cls_sample_data_visible") and update it via
> set_state("cls_sample_data_visible", new_value) when the "Show / Hide Sample
> Data" button (key "cls_toggle_sample_data") is clicked; also replace the
> subsequent st.session_state.get("cls_sample_data_visible") check with
> get_state("cls_sample_data_visible") so the component uses the shared state
> utilities from bfs2/ui/streamlit_app/state.py.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit f131c6b

**`bfs2/ui/streamlit_app/pages/classification.py` L337** — @derekthirstrup:

> Fixed in f131c6b: renamed `_mtime` → `mtime_ns` on both `_load_features_preview` and `_read_model_bytes` so Streamlit includes it in the cache key, and switched `_file_mtime` to return `st_mtime_ns` (nanosecond int).

**`bfs2/ui/streamlit_app/pages/classification.py` L956** — @derekthirstrup:

> Fixed in f131c6b: replaced direct `st.session_state` access with `set_state`/`get_state` from `bfs2/ui/streamlit_app/state.py`.

**`bfs2/ui/streamlit_app/pages/classification.py` L956** — @coderabbitai[bot]:

> `@derekthirstrup`, confirmed — the fix is already reflected in the file content, with both the toggle and the visibility check now going through `set_state`/`get_state` from `state.py`. Thanks for addressing this!
> 
> <!-- <review_comment_addressed> -->
> 
> <!-- This is an auto-generated reply by CodeRabbit -->

**`bfs2/ui/streamlit_app/pages/classification.py` L337** — @coderabbitai[bot]:

> `@derekthirstrup`, confirmed — the fix in f131c6b looks correct. Renaming to `mtime_ns` ensures Streamlit includes the mtime value in the cache key, and using `st_mtime_ns` (nanosecond integer) provides sub-second precision for detecting rapid file edits. Both `_load_features_preview` and `_read_model_bytes` now properly invalidate on file changes.
> 
> <!-- <review_comment_addressed> -->
> 
> <!-- This is an auto-generated reply by CodeRabbit -->

---

## Conversation

**@coderabbitai[bot]** (2026-05-12T19:53:55Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
No actionable comments were generated in the recent review. 🎉

<details>
<summary>ℹ️ Recent review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `eec16bcc-08ec-474f-83b8-eb14f9b41656`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 5a2183a689002dd29d8e21fe73907459eaded8a0 and f131c6b63a7da9a8044a8c69e1b8326fa1ce68ca.

</details>

<details>
<summary>📒 Files selected for processing (2)</summary>

* `bfs2/ui/streamlit_app/pages/classification.py`
* `tests/test_classification_page_perf.py`

</details>

<details>
<summary>✅ Files skipped from review due to trivial changes (1)</summary>

* tests/test_classification_page_perf.py

</details>

</details>

---


<!-- walkthrough_start -->

## Walkthrough

This PR optimizes Streamlit UI performance by adding caching to expensive filesystem operations. Directory scanning functions across classification and visualize pages gain `@st.cache_data` decorators (10s TTL), and three new cached helpers reduce repeated reads of feature files and model pickles. UI tabs are refactored to gate preview loading behind a button and use cached byte reads during model export.

## Changes

**Streamlit Performance Caching**

|Layer / File(s)|Summary|
|---|---|
|**Directory scanning caching** <br> `bfs2/ui/streamlit_app/pages/classification.py`, `bfs2/ui/streamlit_app/pages/visualize.py`|`scan_mask_directories`, `scan_image_directories`, and `scan_prediction_files` are wrapped with `@st.cache_data(ttl=10, show_spinner=False)` to prevent repeated directory tree walks on widget reruns.|
|**Cached file I/O helpers** <br> `bfs2/ui/streamlit_app/pages/classification.py`|Three new functions: `_file_mtime()` returns filesystem mtime for cache keys, `_load_features_preview()` loads CSV/parquet previews keyed by path+mtime (cached, ttl=60s), and `_read_model_bytes()` caches model pickle/joblib byte reads (cached, ttl=60s).|
|**UI integration of cached loaders** <br> `bfs2/ui/streamlit_app/pages/classification.py`|Training Data tab replaces expander auto-loader with button-gated preview via `_load_features_preview()`. Model Management tab uses `_read_model_bytes()` for export to avoid re-reading large model files on unrelated UI toggles.|
|**Performance helper tests** <br> `tests/test_classification_page_perf.py`|Unit tests for `_file_mtime` (stat retrieval, missing file handling), `_load_features_preview` (CSV/parquet row counts and column validation), and `_read_model_bytes` (byte integrity).|

## Estimated code review effort

🎯 3 (Moderate) | ⏱️ ~20 minutes

<!-- walkthrough_end -->

<!-- pre_merge_checks_walkthrough_start -->

<details>
<summary>🚥 Pre-merge checks | ✅ 4 | ❌ 1</summary>

### ❌ Failed checks (1 warning)

|     Check name     | Status     | Explanation                                                                           | Resolution                                                                         |
| :----------------: | :--------- | :------------------------------------------------------------------------------------ | :--------------------------------------------------------------------------------- |
| Docstring Coverage | ⚠️ Warning | Docstring coverage is 68.75% which is insufficient. The required threshold is 80.00%. | Write docstrings for the functions missing them to satisfy the coverage threshold. |

<details>
<summary>✅ Passed checks (4 passed)</summary>

|         Check name         | Status   | Explanation                                                                                                                                                                                                                      |
| :------------------------: | :------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|         Title check        | ✅ Passed | The title accurately summarizes the primary change: adding caching to directory scans and lazy file reads on classification/visualize pages to improve performance.                                                              |
|      Description check     | ✅ Passed | The PR description covers the core issue, solution, and testing. However, it lacks several template sections like Type of Change checkboxes, detailed Testing section with coverage metrics, and other standard checklist items. |
|     Linked Issues check    | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                                                                         |
| Out of Scope Changes check | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                                                                         |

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

**@codecov[bot]** (2026-05-12T20:00:00Z):

## [Codecov](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/239?dropdown=coverage&src=pr&el=h1&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) Report
:white_check_mark: All modified and coverable lines are covered by tests.

[![Impacted file tree graph](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/239/graphs/tree.svg?width=650&height=150&src=pr&token=SLXZGWKD1P&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/239?src=pr&el=tree&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)

```diff
@@            Coverage Diff             @@
##             main     #239      +/-   ##
==========================================
+ Coverage   41.38%   46.87%   +5.48%     
==========================================
  Files         103      114      +11     
  Lines       33596    37564    +3968     
==========================================
+ Hits        13904    17608    +3704     
- Misses      19692    19956     +264     
```

| [Flag](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/239/flags?src=pr&el=flags&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | Coverage Δ | |
|---|---|---|
| [unittests](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/239/flags?src=pr&el=flag&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | `46.87% <ø> (+5.48%)` | :arrow_up: |

Flags with carried forward coverage won't be shown. [Click here](https://docs.codecov.io/docs/carryforward-flags?utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup#carryforward-flags-in-the-pull-request-comment) to find out more.
[see 16 files with indirect coverage changes](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/239/indirect-changes?src=pr&el=tree-more&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)
<details><summary> :rocket: New features to boost your workflow: </summary>

- :snowflake: [Test Analytics](https://docs.codecov.com/docs/test-analytics): Detect flaky tests, report on failures, and find test suite problems.
</details>
