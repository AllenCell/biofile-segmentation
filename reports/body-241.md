## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/241
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-12T21:47:11Z
- **Merge commit:** `9de3edb7817ba85df81632f7d11665042dabc38f`

---

## Original PR description

## Summary

- Selecting a trained model on the Segment / Classification pages stalled for 10+ seconds because each widget rerun re-walked the model bundle directory tree.
- Wrap `discover_cellpose_variants`, `list_cellpose_models`, `list_cellpose_variant_options`, and `list_classification_models` in `@st.cache_data(ttl=10, show_spinner=False)` (matching PR #239's pattern for `scan_mask_directories`).
- Downgrade the "No bundled `<role>` models discovered" log line from WARNING to INFO. The Segment page already shows this state as a visible caption; the recurring WARNING on every rerun was showing up as console noise. Caching also limits its log frequency to ~once per 10s per unique (role, dir, variant).

## Why

`list_cellpose_models()` iterates every model folder under `<dir>/<variant>/<role>/` and, for each one, calls `_resolve_model_weights_file()` which performs another `iterdir()` inside the folder. With a few dozen training-run folders this is O(n²) on every Streamlit rerun. `discover_cellpose_variants()` did a double-walk for similar reasons. Both functions were called from `segment.py:506,539,682` and `classification.py:1263` on every rerun.

The functions are only called from Streamlit pages, so a Streamlit-level cache is safe. The cache key is the function arguments (dir + role + variant) — relative-path callers with different `cwd`s get separate entries; tests use an autouse fixture to clear caches between cases so `monkeypatch.chdir` tests don't collide.

## Test plan

- [x] `pytest tests/unit/test_model_discovery.py` — 41 tests pass (37 existing + 4 new cache-hit / log-level tests)
- [x] `ruff check bfs2/ tests/` — clean
- [x] `mypy bfs2/` — clean
- [x] `pytest -m unit -q` — 2658 passed; 2 pre-existing failures (`test_lf_trt_engine_thread_safety` needs CUDA, `test_merge_nuclei_channels_reuses_existing_when_not_overwrite` flakes on WSL filesystem ns timestamp resolution — both fail identically on `origin/main`)
- [ ] Manual UI verification: open Segment page on a project whose `models/cellpose/` has >10 variant folders; confirm widget toggles no longer hang for 10s

🤖 Generated with [Claude Code](https://claude.com/claude-code)

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->

## Summary by CodeRabbit

* **Performance Improvements**
  * Model discovery and listing operations are now cached to reduce redundant filesystem operations during application reruns, improving responsiveness.

* **Bug Fixes**
  * Updated logging behavior for missing model directories from warnings to informational messages.

* **Tests**
  * Added unit tests to verify caching behavior and ensure proper log levels for edge cases.

[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/241)

<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Reviews on personal PR

### COMMENTED — @coderabbitai[bot] (2026-05-12T20:56:36Z)



<details>
<summary>🧹 Nitpick comments (1)</summary><blockquote>

<details>
<summary>tests/unit/test_model_discovery.py (1)</summary><blockquote>

`547-645`: _⚡ Quick win_

**Add a cache-hit test for `list_cellpose_variant_options` too.**

This section validates 3 cached helpers, but `list_cellpose_variant_options` now has its own cache wrapper and should get direct cache-hit/clear coverage as well.




<details>
<summary>✅ Suggested test addition</summary>

```diff
+@pytest.mark.unit
+def test_list_cellpose_variant_options_cache_hit(tmp_path: Path) -> None:
+    """list_cellpose_variant_options caches its result across calls."""
+    (tmp_path / "variant_a" / "nuclei" / "m").mkdir(parents=True)
+    (tmp_path / "variant_a" / "nuclei" / "m" / "weights").write_bytes(b"x")
+
+    first = list_cellpose_variant_options(str(tmp_path))
+    assert first == [("(flat / no variant)", ""), ("variant_a", "variant_a")]
+
+    (tmp_path / "variant_b" / "nuclei" / "m").mkdir(parents=True)
+    (tmp_path / "variant_b" / "nuclei" / "m" / "weights").write_bytes(b"x")
+
+    cached = list_cellpose_variant_options(str(tmp_path))
+    assert cached == first
+
+    list_cellpose_variant_options.clear()
+    fresh = list_cellpose_variant_options(str(tmp_path))
+    assert fresh == [
+        ("(flat / no variant)", ""),
+        ("variant_a", "variant_a"),
+        ("variant_b", "variant_b"),
+    ]
```
</details>

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@tests/unit/test_model_discovery.py` around lines 547 - 645, Add a unit test
that asserts list_cellpose_variant_options is cached across calls and respects
.clear(): create a tmp_path variant directory with expected structure (e.g.,
tmp_path/"variant_a"/"nuclei"/"m"/"weights"), call
list_cellpose_variant_options(str(tmp_path)) and record the result, add a second
variant directory, call again and assert the result is unchanged (cache hit),
then call list_cellpose_variant_options.clear() and call once more to assert
both variants are returned; reference the list_cellpose_variant_options symbol
to locate and wrap the same pattern used in tests for
discover_cellpose_variants/list_cellpose_models/list_classification_models.
```

</details>

</blockquote></details>

</blockquote></details>

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Nitpick comments:
In `@tests/unit/test_model_discovery.py`:
- Around line 547-645: Add a unit test that asserts
list_cellpose_variant_options is cached across calls and respects .clear():
create a tmp_path variant directory with expected structure (e.g.,
tmp_path/"variant_a"/"nuclei"/"m"/"weights"), call
list_cellpose_variant_options(str(tmp_path)) and record the result, add a second
variant directory, call again and assert the result is unchanged (cache hit),
then call list_cellpose_variant_options.clear() and call once more to assert
both variants are returned; reference the list_cellpose_variant_options symbol
to locate and wrap the same pattern used in tests for
discover_cellpose_variants/list_cellpose_models/list_classification_models.
```

</details>

---

<details>
<summary>ℹ️ Review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `961335d0-f94b-4b3b-a17c-5bd7d5feeb00`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 99703e1f1f23b6739e289b07032b0c62a2a632d4 and 3428d03f94c30119a4461c35801c448969dcda62.

</details>

<details>
<summary>📒 Files selected for processing (2)</summary>

* `bfs2/ui/streamlit_app/model_discovery.py`
* `tests/unit/test_model_discovery.py`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

---

## Conversation

**@coderabbitai[bot]** (2026-05-12T20:54:08Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
<!-- walkthrough_start -->

## Walkthrough

This PR adds Streamlit caching to four model discovery helper functions to prevent redundant filesystem walks during widget reruns. The functions are cached for 10 seconds, a missing Cellpose directory log is downgraded to info level, and new tests verify cache behavior and isolation.

## Changes

**Model Discovery Caching**

| Layer / File(s) | Summary |
|---|---|
| **Streamlit caching for model discovery functions** <br> `bfs2/ui/streamlit_app/model_discovery.py` | Imported `streamlit as st` and applied `@st.cache_data(ttl=10, show_spinner=False)` to `discover_cellpose_variants`, `list_cellpose_models`, `list_cellpose_variant_options`, and `list_classification_models`. Docstrings updated to document caching; missing Cellpose role directory log downgraded from warning to info. |
| **Cache isolation and caching behavior tests** <br> `tests/unit/test_model_discovery.py` | Added `autouse` fixture that clears cached discovery helpers before each test to prevent cross-test cache pollution. Extended tests verify that repeated calls return cached results even after filesystem modifications, that cache clearing exposes new models, and that missing-directory discovery logs at info level. |

## Estimated code review effort

🎯 2 (Simple) | ⏱️ ~10 minutes

## Possibly related PRs

- [derekthirstrup/BFS#192](https://github.com/AllenCell/biofile-segmentation/pull/192): Modifies `list_cellpose_models` logging for missing role directories; this PR downngrades that log from warning to info and adds caching.

<!-- walkthrough_end -->

<!-- pre_merge_checks_walkthrough_start -->

<details>
<summary>🚥 Pre-merge checks | ✅ 5</summary>

<details>
<summary>✅ Passed checks (5 passed)</summary>

|         Check name         | Status   | Explanation                                                                                                                                                                                                                                                                              |
| :------------------------: | :------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|         Title check        | ✅ Passed | The title clearly and concisely summarizes the main change: adding Streamlit caching to model discovery functions to improve performance.                                                                                                                                                |
|      Description check     | ✅ Passed | The description covers the key aspects: problem statement, solution, implementation details, test coverage, and caching strategy. However, it deviates from the template structure and lacks some sections like explicit Type of Change selection and complete Testing/Coverage details. |
|     Docstring Coverage     | ✅ Passed | Docstring coverage is 100.00% which is sufficient. The required threshold is 80.00%.                                                                                                                                                                                                     |
|     Linked Issues check    | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                                                                                                                                 |
| Out of Scope Changes check | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                                                                                                                                 |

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


<!-- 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 -->

<!-- internal state end -->

**@codecov[bot]** (2026-05-12T20:59:21Z):

## [Codecov](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/241?dropdown=coverage&src=pr&el=h1&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) Report
:white_check_mark: All modified and coverable lines are covered by tests.

[![Impacted file tree graph](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/241/graphs/tree.svg?width=650&height=150&src=pr&token=SLXZGWKD1P&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/241?src=pr&el=tree&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)

```diff
@@            Coverage Diff             @@
##             main     #241      +/-   ##
==========================================
+ Coverage   41.38%   46.87%   +5.48%     
==========================================
  Files         103      114      +11     
  Lines       33596    37564    +3968     
==========================================
+ Hits        13904    17608    +3704     
- Misses      19692    19956     +264     
```

| [Flag](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/241/flags?src=pr&el=flags&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | Coverage Δ | |
|---|---|---|
| [unittests](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/241/flags?src=pr&el=flag&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | `46.87% <ø> (+5.48%)` | :arrow_up: |

Flags with carried forward coverage won't be shown. [Click here](https://docs.codecov.io/docs/carryforward-flags?utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup#carryforward-flags-in-the-pull-request-comment) to find out more.
[see 17 files with indirect coverage changes](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/241/indirect-changes?src=pr&el=tree-more&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)
<details><summary> :rocket: New features to boost your workflow: </summary>

- :snowflake: [Test Analytics](https://docs.codecov.com/docs/test-analytics): Detect flaky tests, report on failures, and find test suite problems.
</details>
