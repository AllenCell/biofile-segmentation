## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/228
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-12T18:37:37Z
- **Merge commit:** `4c35a3c045c52a551f41cee8f146bc099348bd0e`

---

## Original PR description

## Summary

The postprocessing page rerendered into a multi-second wait on every widget toggle once OME-Zarr conversion had run. Root cause: `scan_zarr_outputs()` walked every chunk file in every selected zarr on every render to compute `size_mb`, and pyramid stores have tens of thousands of chunks. This also triggered the `KeyError: 'bfs2'` import races you'd see in the console when Streamlit reruns overlapped a slow render.

- `scan_zarr_outputs` gains `compute_size: bool = True`. Page render passes `False` so the per-chunk stat walk is skipped. `size_mb` is the only consumer of those stats (CSV manifest writer); the writer now recomputes it lazily via a new `compute_zarr_size_mb()` helper.
- `_discover_zarr_folders` / `_discover_packaging_artifacts` are cached with `@st.cache_data(ttl=30)`. Their internal `rglob` walks were also descending into the zarr chunk forest; both now stop at `.zarr` boundaries. The conversion-complete path clears both caches so new zarrs appear immediately.
- Demoted the module-level `GPU Ridge classifier available...` log from INFO to DEBUG. It was reachable from postprocessing via `segment.py → model_discovery → bfs2.classification.__init__` and re-fired on every Streamlit re-import.

## Test plan

- [x] `pytest tests/test_postprocessing/ -q` (133 passed)
- [x] `ruff check` clean on all touched files
- [x] New unit tests cover `compute_size=False`, default `True`, `compute_zarr_size_mb`, and CSV writer's lazy size recompute
- [ ] `/verify-app` on a real pyramid OME-Zarr project — confirm widget toggles are instant and CSV manifest still has accurate `size_mb`

🤖 Generated with [Claude Code](https://claude.com/claude-code)

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->
## Summary by CodeRabbit

* **Performance Improvements**
  * Deferred Zarr size computation for faster manifest generation and CSV output; directory discovery cached to reduce filesystem work.
* **User Interface**
  * Postprocessing page: faster artifact discovery, clearer selection defaults (empty = all), and improved TIFF conversion target handling; caches cleared after conversion so new outputs appear.
* **Chores**
  * Reduced noise from GPU availability logging.
* **Tests**
  * New tests covering sizing behavior and target-resolution logic.
<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Reviews on personal PR

### COMMENTED — @coderabbitai[bot] (2026-05-08T20:40:24Z)

**Actionable comments posted: 1**

> [!CAUTION]
> Some comments are outside the diff and can’t be posted inline due to platform limitations.
> 
> 
> 
> <details>
> <summary>⚠️ Outside diff range comments (2)</summary><blockquote>
> 
> <details>
> <summary>bfs2/ui/streamlit_app/pages/postprocessing.py (1)</summary><blockquote>
> 
> `1471-1492`: _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **Cache invalidation alone doesn't fix `Run All Postprocessing`.**
> 
> This refreshes the *next* render, but the same click still passes the pre-conversion `selected_package_items` into network copy and manifest generation. Newly written Zarrs are therefore omitted from steps 2 and 3 until the page reruns. Rebuild the package list after conversion, or force a rerun before continuing.
> 
>  
> 
> 
> Also applies to: 1707-1710
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/ui/streamlit_app/pages/postprocessing.py` around lines 1471 - 1492, The
> post-conversion flow currently uses the stale selected_package_items for
> _run_network_copy and _run_manifest_generation; after the conversion step
> completes you must refresh the package list or force a Streamlit rerun so the
> new Zarrs are included. Update the code after the conversion routine to either
> rebuild selected_package_items by calling the same package-listing helper used
> earlier (e.g., the function that originally populated selected_package_items /
> manifest list) before calling _run_network_copy and _run_manifest_generation, or
> call st.experimental_rerun immediately after conversion to restart the page with
> up-to-date state; ensure the refreshed variable is passed into _run_network_copy
> and _run_manifest_generation.
> ```
> 
> </details>
> 
> </blockquote></details>
> <details>
> <summary>bfs2/postprocessing/manifest_generator.py (1)</summary><blockquote>
> 
> `56-71`: _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_
> 
> **`glob("**/*.zarr")` still traverses chunk directories even with `compute_size=False`.**
> 
> `compute_size=False` skips the per-chunk `stat()` walk, but the glob pattern itself continues traversing all nested directories. Testing confirms a realistic pyramid OME-Zarr store causes 94+ filesystem scans to find a single store, defeating the performance goal stated in the docstring ("fast UI listings"). The fix requires boundary-aware traversal that stops at `.zarr` store boundaries rather than continuing into chunk hierarchies.
> 
> <details>
> <summary>♻️ Suggested boundary-pruning approach</summary>
> 
> ```diff
> -    if recursive:
> -        pattern = "**/*.zarr"
> -    else:
> -        pattern = "*.zarr"
> -
> -    for zarr_path in output_dir.glob(pattern):
> +    def _iter_zarr_dirs(root: Path) -> list[Path]:
> +        if not recursive:
> +            return sorted(p for p in root.iterdir() if p.is_dir() and p.suffix == ".zarr")
> +
> +        found: list[Path] = []
> +        stack = [root]
> +        while stack:
> +            current = stack.pop()
> +            for entry in current.iterdir():
> +                if not entry.is_dir():
> +                    continue
> +                if entry.suffix == ".zarr":
> +                    found.append(entry)
> +                    continue  # stop at the store boundary
> +                stack.append(entry)
> +        return sorted(found)
> +
> +    for zarr_path in _iter_zarr_dirs(output_dir):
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
> In `@bfs2/postprocessing/manifest_generator.py` around lines 56 - 71, The current
> traversal uses glob("**/*.zarr") and still descends into .zarr stores (causing
> many filesystem scans); change the directory scan in the function that takes
> compute_size: bool to a boundary-aware walk: use os.walk or pathlib.Path.rglob
> but when you encounter a directory whose name endswith(".zarr") (or whose
> Path.suffix == ".zarr") treat it as a store — record it and do not recurse into
> that directory (i.e., prune that subtree), and only perform the per-chunk stat
> walk when compute_size is True; reference the compute_size parameter and replace
> occurrences of glob("**/*.zarr") with this pruned walk logic so .zarr chunk
> hierarchies are skipped when compute_size is False.
> ```
> 
> </details>
> 
> </blockquote></details>
> 
> </blockquote></details>

<details>
<summary>🧹 Nitpick comments (1)</summary><blockquote>

<details>
<summary>tests/test_postprocessing/test_manifest_generator.py (1)</summary><blockquote>

`118-136`: _⚡ Quick win_

**This test doesn't actually prove the walk was skipped.**

It only asserts `size_mb == 0.0`, so it still passes if discovery keeps traversing every chunk directory and merely skips the size sum. Patch the traversal/stat path and assert it is not touched; otherwise the perf regression this PR is targeting can slip through.

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@tests/test_postprocessing/test_manifest_generator.py` around lines 118 - 136,
The test currently only checks size_mb but doesn't verify that filesystem
traversal/statting was avoided; update
test_scan_zarr_outputs_compute_size_false_skips_walk to monkeypatch the
traversal/stat path (e.g., patch os.walk or pathlib.Path.stat) to either raise
an AssertionError if invoked or to record calls, then call
scan_zarr_outputs(recursive=True, compute_size=False) and assert no
traversal/stat calls occurred; reference the target function scan_zarr_outputs
and the test name test_scan_zarr_outputs_compute_size_false_skips_walk when
making the change.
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
In `@bfs2/ui/streamlit_app/pages/postprocessing.py`:
- Around line 1358-1361: The UI scanning call uses scan_zarr_outputs(...,
compute_size=False) so selected_package_items contain size_mb=0.0 and those
placeholders get passed to copy_to_network(), producing 0 MB logs; fix by
ensuring sizes are computed before network copy: either call scan_zarr_outputs
with compute_size=True when populating selected_package_items for the copy path,
or update copy_to_network(src_path, ...) to ignore size_mb and derive actual
byte counts from src_path (stat the files or walk the Zarr store) and use that
for logging and transfer stats; update references to selected_package_items,
scan_zarr_outputs, size_mb, and copy_to_network/src_path accordingly.

---

Outside diff comments:
In `@bfs2/postprocessing/manifest_generator.py`:
- Around line 56-71: The current traversal uses glob("**/*.zarr") and still
descends into .zarr stores (causing many filesystem scans); change the directory
scan in the function that takes compute_size: bool to a boundary-aware walk: use
os.walk or pathlib.Path.rglob but when you encounter a directory whose name
endswith(".zarr") (or whose Path.suffix == ".zarr") treat it as a store — record
it and do not recurse into that directory (i.e., prune that subtree), and only
perform the per-chunk stat walk when compute_size is True; reference the
compute_size parameter and replace occurrences of glob("**/*.zarr") with this
pruned walk logic so .zarr chunk hierarchies are skipped when compute_size is
False.

In `@bfs2/ui/streamlit_app/pages/postprocessing.py`:
- Around line 1471-1492: The post-conversion flow currently uses the stale
selected_package_items for _run_network_copy and _run_manifest_generation; after
the conversion step completes you must refresh the package list or force a
Streamlit rerun so the new Zarrs are included. Update the code after the
conversion routine to either rebuild selected_package_items by calling the same
package-listing helper used earlier (e.g., the function that originally
populated selected_package_items / manifest list) before calling
_run_network_copy and _run_manifest_generation, or call st.experimental_rerun
immediately after conversion to restart the page with up-to-date state; ensure
the refreshed variable is passed into _run_network_copy and
_run_manifest_generation.

---

Nitpick comments:
In `@tests/test_postprocessing/test_manifest_generator.py`:
- Around line 118-136: The test currently only checks size_mb but doesn't verify
that filesystem traversal/statting was avoided; update
test_scan_zarr_outputs_compute_size_false_skips_walk to monkeypatch the
traversal/stat path (e.g., patch os.walk or pathlib.Path.stat) to either raise
an AssertionError if invoked or to record calls, then call
scan_zarr_outputs(recursive=True, compute_size=False) and assert no
traversal/stat calls occurred; reference the target function scan_zarr_outputs
and the test name test_scan_zarr_outputs_compute_size_false_skips_walk when
making the change.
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

**Run ID**: `e3ef51fd-cba6-41e8-928e-afd97f303d02`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between b4f45a2ee732132c594eba8300352df3667951a1 and fd8262aa7d929ce04d31b7f1187fde6bcab07ccb.

</details>

<details>
<summary>📒 Files selected for processing (4)</summary>

* `bfs2/classification/classifier_trainer.py`
* `bfs2/postprocessing/manifest_generator.py`
* `bfs2/ui/streamlit_app/pages/postprocessing.py`
* `tests/test_postprocessing/test_manifest_generator.py`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

---

## Inline review comments

**`bfs2/ui/streamlit_app/pages/postprocessing.py` L1386** — @coderabbitai[bot]:

> _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Don't feed `copy_to_network()` zero-size placeholders.**
> 
> `selected_package_items` is reused for both manifest generation and network copy. After this change, every selected Zarr carries `size_mb=0.0`, so copy logs and transfer stats report `0.0 MB` / `0 MB/s` even when large stores are being copied. Recompute sizes before the copy path, or let `copy_to_network()` derive bytes from `src_path` instead of trusting UI metadata.
> 
> <details>
> <summary>🤖 Prompt for AI Agents</summary>
> 
> ```
> Verify each finding against current code. Fix only still-valid issues, skip the
> rest with a brief reason, keep changes minimal, and validate.
> 
> In `@bfs2/ui/streamlit_app/pages/postprocessing.py` around lines 1358 - 1361, The
> UI scanning call uses scan_zarr_outputs(..., compute_size=False) so
> selected_package_items contain size_mb=0.0 and those placeholders get passed to
> copy_to_network(), producing 0 MB logs; fix by ensuring sizes are computed
> before network copy: either call scan_zarr_outputs with compute_size=True when
> populating selected_package_items for the copy path, or update
> copy_to_network(src_path, ...) to ignore size_mb and derive actual byte counts
> from src_path (stat the files or walk the Zarr store) and use that for logging
> and transfer stats; update references to selected_package_items,
> scan_zarr_outputs, size_mb, and copy_to_network/src_path accordingly.
> ```
> 
> </details>
> 
> <!-- fingerprinting:phantom:medusa:grasshopper -->
> 
> <!-- This is an auto-generated comment by CodeRabbit -->

---

## Conversation

**@coderabbitai[bot]** (2026-05-08T20:34:01Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/228)
No actionable comments were generated in the recent review. 🎉

<details>
<summary>ℹ️ Recent review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `e3c334d0-a608-4fde-a26b-b63191e4fe37`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between fd8262aa7d929ce04d31b7f1187fde6bcab07ccb and 8630c0e23279a92e08c36389d5e315d410938b5e.

</details>

<details>
<summary>📒 Files selected for processing (2)</summary>

* `bfs2/ui/streamlit_app/pages/postprocessing.py`
* `tests/test_postprocessing/test_postprocessing_discovery.py`

</details>

<details>
<summary>✅ Files skipped from review due to trivial changes (1)</summary>

* tests/test_postprocessing/test_postprocessing_discovery.py

</details>

</details>

---


<!-- walkthrough_start -->

## Walkthrough

This PR optimizes Zarr manifest scanning and generation by making size computation conditional and deferred. `scan_zarr_outputs()` gains a `compute_size` parameter to skip expensive directory traversal; sizes are instead computed lazily during CSV generation. The Streamlit UI adds caching to directory discovery and calls the scanner with computation disabled, improving interactive responsiveness. Tests verify the new conditional behavior and lazy computation logic.

## Changes

**Zarr Manifest Sizing Optimization**

| Layer / File(s) | Summary |
|---|---|
| **API Contracts & Helper Functions** <br> `bfs2/postprocessing/manifest_generator.py` | `scan_zarr_outputs()` signature adds `compute_size: bool = True` parameter; new `compute_zarr_size_mb()` helper computes Zarr directory size in MB. |
| **Conditional Size Computation** <br> `bfs2/postprocessing/manifest_generator.py` | `scan_zarr_outputs()` skips directory traversal when `compute_size=False`, returning `size_mb=0.0`; conditional logic preserves other per-item metadata. |
| **Lazy Size Computation in CSV Generation** <br> `bfs2/postprocessing/manifest_generator.py` | `generate_manifest(..., format="csv")` recomputes `size_mb` on-demand for items with zero or missing size using `compute_zarr_size_mb()` or `stat()` before writing CSV rows. |
| **UI Caching & Discovery Optimization** <br> `bfs2/ui/streamlit_app/pages/postprocessing.py` | `_discover_zarr_folders()` and `_discover_packaging_artifacts()` are cached for 30s; directory traversal skips `.zarr` directories; `scan_zarr_outputs()` called with `compute_size=False`; caches invalidated after conversion. |
| **Tests & Verification** <br> `tests/test_postprocessing/test_manifest_generator.py`, `tests/test_postprocessing/test_postprocessing_discovery.py` | Unit tests verify `compute_size=False` returns `size_mb=0.0`, `compute_zarr_size_mb()` sums chunk sizes, handles missing paths, CSV generation recomputes zero-valued sizes, and `_resolve_tiff_targets` selection behavior. |
| **Logging Refinement** <br> `bfs2/classification/classifier_trainer.py` | GPU Ridge availability message changed from `logger.info()` to `logger.debug()`. |

## Estimated code review effort

🎯 3 (Moderate) | ⏱️ ~20 minutes

## Possibly related PRs

- [derekthirstrup/BFS#77](https://github.com/AllenCell/biofile-segmentation/pull/77): Prior changes to `scan_zarr_outputs()` and manifest generation behavior in the same module.
- [derekthirstrup/BFS#133](https://github.com/AllenCell/biofile-segmentation/pull/133): Overlapping changes to Streamlit postprocessing discovery and manifest logic.

<!-- walkthrough_end -->

<!-- pre_merge_checks_walkthrough_start -->

<details>
<summary>🚥 Pre-merge checks | ✅ 5</summary>

<details>
<summary>✅ Passed checks (5 passed)</summary>

|         Check name         | Status   | Explanation                                                                                                                                                                                                    |
| :------------------------: | :------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|         Title check        | ✅ Passed | The title clearly summarizes the main performance fix: making the postprocessing page render fast on pyramid OME-Zarr projects, which aligns with the core change addressing slow re-renders.                  |
|      Description check     | ✅ Passed | The description provides a clear summary of the problem, solution, and test plan, but is missing several template sections like manual testing details, performance benchmarks, and final verification status. |
|     Docstring Coverage     | ✅ Passed | Docstring coverage is 90.91% which is sufficient. The required threshold is 80.00%.                                                                                                                            |
|     Linked Issues check    | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                                                       |
| Out of Scope Changes check | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                                                                                       |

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

**@codecov[bot]** (2026-05-08T20:39:19Z):

## [Codecov](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228?dropdown=coverage&src=pr&el=h1&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) Report
:x: Patch coverage is `77.27273%` with `5 lines` in your changes missing coverage. Please review.

| [Files with missing lines](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228?dropdown=coverage&src=pr&el=tree&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | Patch % | Lines |
|---|---|---|
| [bfs2/postprocessing/manifest\_generator.py](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228?src=pr&el=tree&filepath=bfs2%2Fpostprocessing%2Fmanifest_generator.py&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup#diff-YmZzMi9wb3N0cHJvY2Vzc2luZy9tYW5pZmVzdF9nZW5lcmF0b3IucHk=) | 80.95% | [4 Missing :warning: ](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228?src=pr&el=tree&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) |
| [bfs2/classification/classifier\_trainer.py](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228?src=pr&el=tree&filepath=bfs2%2Fclassification%2Fclassifier_trainer.py&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup#diff-YmZzMi9jbGFzc2lmaWNhdGlvbi9jbGFzc2lmaWVyX3RyYWluZXIucHk=) | 0.00% | [1 Missing :warning: ](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228?src=pr&el=tree&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) |

[![Impacted file tree graph](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228/graphs/tree.svg?width=650&height=150&src=pr&token=SLXZGWKD1P&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228?src=pr&el=tree&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)

```diff
@@            Coverage Diff             @@
##             main     #228      +/-   ##
==========================================
+ Coverage   41.38%   46.87%   +5.48%     
==========================================
  Files         103      114      +11     
  Lines       33596    37564    +3968     
==========================================
+ Hits        13904    17608    +3704     
- Misses      19692    19956     +264     
```

| [Flag](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228/flags?src=pr&el=flags&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | Coverage Δ | |
|---|---|---|
| [unittests](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228/flags?src=pr&el=flag&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | `46.87% <77.27%> (+5.48%)` | :arrow_up: |

Flags with carried forward coverage won't be shown. [Click here](https://docs.codecov.io/docs/carryforward-flags?utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup#carryforward-flags-in-the-pull-request-comment) to find out more.

| [Files with missing lines](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228?dropdown=coverage&src=pr&el=tree&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup) | Coverage Δ | |
|---|---|---|
| [bfs2/classification/classifier\_trainer.py](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228?src=pr&el=tree&filepath=bfs2%2Fclassification%2Fclassifier_trainer.py&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup#diff-YmZzMi9jbGFzc2lmaWNhdGlvbi9jbGFzc2lmaWVyX3RyYWluZXIucHk=) | `52.71% <0.00%> (ø)` | |
| [bfs2/postprocessing/manifest\_generator.py](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228?src=pr&el=tree&filepath=bfs2%2Fpostprocessing%2Fmanifest_generator.py&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup#diff-YmZzMi9wb3N0cHJvY2Vzc2luZy9tYW5pZmVzdF9nZW5lcmF0b3IucHk=) | `83.02% <80.95%> (-0.72%)` | :arrow_down: |

... and [15 files with indirect coverage changes](https://app.codecov.io/gh/AllenCell/biofile-segmentation/pull/228/indirect-changes?src=pr&el=tree-more&utm_medium=referral&utm_source=github&utm_content=comment&utm_campaign=pr+comments&utm_term=Derek+Thirstrup)
<details><summary> :rocket: New features to boost your workflow: </summary>

- :snowflake: [Test Analytics](https://docs.codecov.com/docs/test-analytics): Detect flaky tests, report on failures, and find test suite problems.
</details>
