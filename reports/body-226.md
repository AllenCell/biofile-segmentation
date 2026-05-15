## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/226
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-08T19:53:17Z
- **Merge commit:** `b4f45a2ee732132c594eba8300352df3667951a1`

---

## Original PR description

## Summary
- Spheroid Thickness plugin was silently dropping per-file CSVs whenever every detected colony in that file had NaN core metrics — typical for early/dense pre-cavitation timepoints where no lumen is detectable. The pool wrapper logged ``UserWarning: One file failed in pool: No labels processed for ...`` and the CSV was never written, even though plots (saved earlier inside ``_compute_metrics_for_label``) were emitted normally. A 97-timepoint timelapse produced 15 CSVs out of 97.
- ``_process_file`` now keeps NaN-core rows and writes them to the CSV. Lumen-dependent fields (e.g. ``bottom_mean_thickness_um``) are NaN; geometry fields (``outer_eq_diam_um``, ``shell_volume_um3``) stay valid. The empty-rows guard is preserved for the genuine "no colonies survived volume/edge filters" case.
- Adds a regression test ``TestProcessFileEmitsNaNCoreMetricRows`` that runs ``_process_file`` on a solid (no-lumen) spheroid mask and asserts the CSV is written with one row whose ``bottom_mean_thickness_um`` is NaN and whose ``outer_eq_diam_um`` is finite.

## Test plan
- [x] ``pytest -m unit`` — 2647 passed (2 unrelated pre-existing env failures: a WSL mtime-granularity flake in ``test_channel_merger`` and a CUDA-required test that fails without a GPU; both reproduce on ``main``)
- [x] ``pytest -m "not slow and not gpu and not unit"`` — 257 passed
- [x] ``ruff check bfs2/ tests/`` — clean
- [x] ``mypy bfs2/`` — no issues
- [ ] Re-run the spheroid thickness plugin on the user's 97-timepoint dataset and confirm all 97 ``*_spheroid_metrics.csv`` files are produced

🤖 Generated with [Claude Code](https://claude.com/claude-code)

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->
## Summary by CodeRabbit

* **Bug Fixes**
  * Retained metrics CSV entries for spheroids with no detectable lumen; lumen-dependent measurements are marked unavailable while geometry metrics remain populated. Logs now report the count of such NaN-core rows.
* **Tests**
  * Added a regression test ensuring a CSV row is emitted for spheroids without lumen and that lumen-dependent fields are recorded as unavailable.
<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Reviews on personal PR

### COMMENTED — @coderabbitai[bot] (2026-05-08T16:17:50Z)

**Actionable comments posted: 2**

<details>
<summary>🧹 Nitpick comments (1)</summary><blockquote>

<details>
<summary>bfs2/plugins/plugin_spheroid_thickness.py (1)</summary><blockquote>

`4243-4249`: _⚡ Quick win_

**Rename/reword the core-metric helper to match the new retention behavior.**

Line 4248 now uses `_has_valid_core_metrics` only for telemetry, but the helper name/docstring still imply invalid rows should be dropped. That semantic mismatch is easy to reintroduce as a regression later.

 

<details>
<summary>Proposed cleanup</summary>

```diff
-def _has_valid_core_metrics(row: dict[str, Any]) -> bool:
-    """True if the row carries finite values for the core thickness/geometry fields.
-
-    A spheroid whose lumen / thickness couldn't be computed (too small, open
-    shell, etc.) returns NaN for these, so the row is noise-only and should
-    not land in the output CSV.
-    """
+def _has_finite_core_metrics(row: dict[str, Any]) -> bool:
+    """True if core thickness/geometry fields are finite.
+
+    Used for diagnostics only (counting/reporting NaN-core rows). Rows are
+    still written to CSV.
+    """
@@
-    n_nan_rows = sum(1 for r in rows if not _has_valid_core_metrics(r))
+    n_nan_rows = sum(1 for r in rows if not _has_finite_core_metrics(r))
```
</details>

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@bfs2/plugins/plugin_spheroid_thickness.py` around lines 4243 - 4249, The
helper _has_valid_core_metrics is misleading because rows with NaN core metrics
are intentionally retained; rename the function (for example to
_core_metrics_measurable_for_telemetry or _is_core_metrics_measurable) and
update its docstring to state explicitly that it is only used for
telemetry/metrics counting (not for filtering/dropping rows), then update all
call sites (e.g. the usage at the block summing n_nan_rows) to the new name so
behavior is unchanged but the intent is clear.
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
In `@tests/test_plugin_spheroid_thickness.py`:
- Around line 783-784: The test class TestProcessFileEmitsNaNCoreMetricRows is
marked as `@pytest.mark.unit` but performs end-to-end I/O and should be an
integration test; update the decorator on the
TestProcessFileEmitsNaNCoreMetricRows class from `@pytest.mark.unit` to
`@pytest.mark.integration` so the test is classified correctly and runs under
integration test suites.
- Line 795: Rename the test method
test_solid_spheroid_with_no_lumen_still_writes_csv to follow the
test_<function>_<scenario>_<outcome> convention (for example:
test_write_csv_solid_spheroid_no_lumen_writes_file) and add a one-line docstring
that briefly states what the test verifies (e.g., "Verifies that a solid
spheroid without a lumen still produces a CSV output"). Update any
references/imports or fixtures that call the old name to the new name.

---

Nitpick comments:
In `@bfs2/plugins/plugin_spheroid_thickness.py`:
- Around line 4243-4249: The helper _has_valid_core_metrics is misleading
because rows with NaN core metrics are intentionally retained; rename the
function (for example to _core_metrics_measurable_for_telemetry or
_is_core_metrics_measurable) and update its docstring to state explicitly that
it is only used for telemetry/metrics counting (not for filtering/dropping
rows), then update all call sites (e.g. the usage at the block summing
n_nan_rows) to the new name so behavior is unchanged but the intent is clear.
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

**Run ID**: `ed8adb43-c9cb-4b4e-a8e8-b0f7d259cd52`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 6bc8fc40c28b93cf432e6ed6a3f5fcada9c33e3f and c585e23aeb60355e67b31d362493feec36160935.

</details>

<details>
<summary>📒 Files selected for processing (2)</summary>

* `bfs2/plugins/plugin_spheroid_thickness.py`
* `tests/test_plugin_spheroid_thickness.py`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

---

## Inline review comments

**`tests/test_plugin_spheroid_thickness.py` L784** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Use `@pytest.mark.integration` for this end-to-end I/O test.**
> 
> This test writes TIFF/CSV and exercises `_process_file` across multiple components, so `@pytest.mark.unit` is misclassified.
> 
> <details>
> <summary>Suggested patch</summary>
> 
> ```diff
> -@pytest.mark.unit
> +@pytest.mark.integration
>  class TestProcessFileEmitsNaNCoreMetricRows:
> ```
> </details>
> 
>  
> 
> As per coding guidelines, `tests/**/*.py`: "Use `@pytest.mark.unit` for fast tests (<1s, no I/O, no GPU), `@pytest.mark.integration` for multi-component tests, ..."
> 
> <!-- suggestion_start -->
> 
> <details>
> <summary>📝 Committable suggestion</summary>
> 
> > ‼️ **IMPORTANT**
> > Carefully review the code before committing. Ensure that it accurately replaces the highlighted code, contains no missing lines, and has no issues with indentation. Thoroughly test & benchmark the code to ensure it meets the requirements.
> 
> ```suggestion
> `@pytest.mark.integration`
> class TestProcessFileEmitsNaNCoreMetricRows:
> ```
> 
> </details>
> 
> <!-- suggestion_end -->
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@tests/test_plugin_spheroid_thickness.py` around lines 783 - 784, The test
> class TestProcessFileEmitsNaNCoreMetricRows is marked as `@pytest.mark.unit` but
> performs end-to-end I/O and should be an integration test; update the decorator
> on the TestProcessFileEmitsNaNCoreMetricRows class from `@pytest.mark.unit` to
> `@pytest.mark.integration` so the test is classified correctly and runs under
> integration test suites.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit 3565423

**`tests/test_plugin_spheroid_thickness.py` L795** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Align the test method name/docstring with the test convention.**
> 
> Line 795 should follow `test_<function>_<scenario>_<outcome>()` and include a method docstring.
> 
> <details>
> <summary>Suggested patch</summary>
> 
> ```diff
> -    def test_solid_spheroid_with_no_lumen_still_writes_csv(self, tmp_path):
> +    def test_process_file_no_lumen_emits_csv_row_with_nan_core_metrics(self, tmp_path):
> +        """Verify _process_file emits a row when lumen metrics are NaN."""
> ```
> </details>
> 
>  
> 
> As per coding guidelines, `tests/**/*.py`: "Use test naming convention `test_<function>_<scenario>_<outcome>()` with docstring describing what the test verifies".
> 
> <!-- suggestion_start -->
> 
> <details>
> <summary>📝 Committable suggestion</summary>
> 
> > ‼️ **IMPORTANT**
> > Carefully review the code before committing. Ensure that it accurately replaces the highlighted code, contains no missing lines, and has no issues with indentation. Thoroughly test & benchmark the code to ensure it meets the requirements.
> 
> ```suggestion
>     def test_process_file_no_lumen_emits_csv_row_with_nan_core_metrics(self, tmp_path):
>         """Verify _process_file emits a row when lumen metrics are NaN."""
> ```
> 
> </details>
> 
> <!-- suggestion_end -->
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@tests/test_plugin_spheroid_thickness.py` at line 795, Rename the test method
> test_solid_spheroid_with_no_lumen_still_writes_csv to follow the
> test_<function>_<scenario>_<outcome> convention (for example:
> test_write_csv_solid_spheroid_no_lumen_writes_file) and add a one-line docstring
> that briefly states what the test verifies (e.g., "Verifies that a solid
> spheroid without a lumen still produces a CSV output"). Update any
> references/imports or fixtures that call the old name to the new name.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:poseidon:hawk -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->
> 
> ✅ Addressed in commit 3565423

---

## Conversation

**@coderabbitai[bot]** (2026-05-08T16:15:07Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/226)
No actionable comments were generated in the recent review. 🎉

<details>
<summary>ℹ️ Recent review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `78b632cc-ea9c-4468-8cf7-7b021b65f81f`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between c585e23aeb60355e67b31d362493feec36160935 and 3565423627b1caa506a08a61f0ed319f3bc50450.

</details>

<details>
<summary>📒 Files selected for processing (1)</summary>

* `tests/test_plugin_spheroid_thickness.py`

</details>

</details>

---


<!-- walkthrough_start -->

## Walkthrough

This PR modifies `_process_file` in the spheroid thickness plugin to preserve colony rows with undetectable lumen (NaN core metrics) instead of filtering them before CSV output. Previously, rows without valid core geometry were dropped; now they are retained and a count is logged. A regression test verifies the new behavior.

## Changes

**NaN-Core Row Retention and Logging**

| Layer / File(s) | Summary |
| --- | --- |
| **Core Row Retention Logic** <br> `bfs2/plugins/plugin_spheroid_thickness.py` | `_process_file` stops filtering rows where core geometry metrics are NaN and instead logs the count of such rows, ensuring all colonies/timepoints are written to the metrics CSV. |
| **Empty DataFrame Guard** <br> `bfs2/plugins/plugin_spheroid_thickness.py` | The "no rows" runtime check is preserved but now applies after rows are retained (rather than after filtering valid-core rows). |
| **Regression Test** <br> `tests/test_plugin_spheroid_thickness.py` | New `TestProcessFileEmitsNaNCoreMetricRows` test class verifies that `_process_file` writes a CSV row for solid spheroids with no detectable lumen, confirming lumen-dependent fields are NaN while geometry-independent metrics remain finite. |

## Estimated code review effort

🎯 3 (Moderate) | ⏱️ ~20 minutes

## Possibly related PRs

- [derekthirstrup/BFS#154](https://github.com/AllenCell/biofile-segmentation/pull/154): Also modifies `_process_file` handling of colony rows and pre-filtering behavior; related to CSV emission logic.
- [derekthirstrup/BFS#159](https://github.com/AllenCell/biofile-segmentation/pull/159): Modifies spheroid thickness plugin behavior around lumen detection and CSV outputs; closely related.
- [derekthirstrup/BFS#156](https://github.com/AllenCell/biofile-segmentation/pull/156): Touches `_process_file` parameter plumbing and colony-filtering used by the plugin; related to the changes here.

<!-- walkthrough_end -->

<!-- pre_merge_checks_walkthrough_start -->

<details>
<summary>🚥 Pre-merge checks | ✅ 4 | ❌ 1</summary>

### ❌ Failed checks (1 warning)

|     Check name     | Status     | Explanation                                                                           | Resolution                                                                         |
| :----------------: | :--------- | :------------------------------------------------------------------------------------ | :--------------------------------------------------------------------------------- |
| Docstring Coverage | ⚠️ Warning | Docstring coverage is 50.00% which is insufficient. The required threshold is 80.00%. | Write docstrings for the functions missing them to satisfy the coverage threshold. |

<details>
<summary>✅ Passed checks (4 passed)</summary>

|         Check name         | Status   | Explanation                                                                                                                                                                         |
| :------------------------: | :------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|         Title check        | ✅ Passed | The title accurately summarizes the main change: the plugin now emits CSV rows even when the lumen is undetectable, which is the core fix addressed in this PR.                     |
|      Description check     | ✅ Passed | The PR description covers the problem, solution, and testing approach comprehensively, though some template sections like manual verification on the user's dataset remain pending. |
|     Linked Issues check    | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                            |
| Out of Scope Changes check | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                            |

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

**@codecov[bot]** (2026-05-08T16:21:21Z):

## [Codecov](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/226?dropdown=coverage&src=pr&el=h1&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) Report
:white_check_mark: All modified and coverable lines are covered by tests.

[![Impacted file tree graph](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/226/graphs/tree.svg?width=650&height=150&src=pr&token=SLXZGWKD1P&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/226?src=pr&el=tree&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)

```diff
@@            Coverage Diff             @@
##             main     #226      +/-   ##
==========================================
+ Coverage   41.38%   46.85%   +5.47%     
==========================================
  Files         103      114      +11     
  Lines       33596    37545    +3949     
==========================================
+ Hits        13904    17593    +3689     
- Misses      19692    19952     +260     
```

| [Flag](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/226/flags?src=pr&el=flags&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | Coverage Δ | |
|---|---|---|
| [unittests](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/226/flags?src=pr&el=flag&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | `46.85% <100.00%> (+5.47%)` | :arrow_up: |

Flags with carried forward coverage won't be shown. [Click here](https://docs.codecov.io/docs/carryforward-flags?utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup#carryforward-flags-in-the-pull-request-comment) to find out more.

| [Files with missing lines](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/226?dropdown=coverage&src=pr&el=tree&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | Coverage Δ | |
|---|---|---|
| [bfs2/plugins/plugin\_spheroid\_thickness.py](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/226?src=pr&el=tree&filepath=bfs2%2Fplugins%2Fplugin_spheroid_thickness.py&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup#diff-YmZzMi9wbHVnaW5zL3BsdWdpbl9zcGhlcm9pZF90aGlja25lc3MucHk=) | `74.26% <100.00%> (+4.58%)` | :arrow_up: |

... and [15 files with indirect coverage changes](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/226/indirect-changes?src=pr&el=tree-more&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)
<details><summary> :rocket: New features to boost your workflow: </summary>

- :snowflake: [Test Analytics](https://docs.codecov.com/docs/test-analytics): Detect flaky tests, report on failures, and find test suite problems.
</details>
