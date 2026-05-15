## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/235
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-11T00:35:27Z
- **Merge commit:** `8019f4062e5c78f70c9d929d20c4ec02a43c453f`

---

## Original PR description

Adds a 7th training recipe covering the full nuclei-segmentation through
spheroid_thickness postprocess plugin pipeline, with starter CSV including
post_network_base for VAST OME-Zarr export. Refreshes
CONTRIBUTING-WORKFLOWS.md to match the post-#234 single-button feedback
footer, documents the mike --alias-type=redirect requirement, and adds
parallel "Adding a new generic workflow" / "Adding a new training recipe"
sections plus a verification-before-merge guide.

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->
## Summary by CodeRabbit

* **New Features**
  * Added "3D spheroid thickness pipeline with VAST export" training workflow: full end-to-end docs, sample configs, GUI and CLI examples, expected outputs, verification checklist, and board/index listing (total recipes now 7).

* **Documentation**
  * Updated contributing guide: consolidated feedback into an always-on "Suggest changes" issue form with optional per-page widget, modernized recipe onboarding and training recipe registration, clarified versioned-release redirect behavior, and added verification-before-merge checks.

[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/235)
<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Reviews on personal PR

### COMMENTED — @coderabbitai[bot] (2026-05-10T22:21:25Z)



> [!CAUTION]
> Some comments are outside the diff and can’t be posted inline due to platform limitations.
> 
> 
> 
> <details>
> <summary>⚠️ Outside diff range comments (2)</summary><blockquote>
> 
> <details>
> <summary>docs/workflows/training/board.html (1)</summary><blockquote>
> 
> `30-30`: _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Fix board lead copy to match the actual recipe count.**
> 
> Line 30 still says “Six self-contained recipes,” but the board now includes seven cards.
> 
>  
> 
> <details>
> <summary>✏️ Proposed fix</summary>
> 
> ```diff
> -  <p class="lead">Six self-contained recipes, each pinned to one acquisition modality. Pick a card to start, drag it across the board as you progress, and copy the record back into your lab notebook when you're done.</p>
> +  <p class="lead">Seven self-contained recipes, each pinned to one acquisition modality. Pick a card to start, drag it across the board as you progress, and copy the record back into your lab notebook when you're done.</p>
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
> In `@docs/workflows/training/board.html` at line 30, Update the lead paragraph
> copy in the board view: change the text inside the <p class="lead"> element (in
> board.html) from “Six self-contained recipes” to “Seven self-contained recipes”
> so the blurb matches the actual number of cards on the board; ensure the rest of
> the sentence ("each pinned to one acquisition modality...") remains unchanged.
> ```
> 
> </details>
> 
> </blockquote></details>
> <details>
> <summary>docs/workflows/training/index.md (1)</summary><blockquote>
> 
> `7-7`: _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_
> 
> **Update stale recipe count in the intro.**
> 
> Line 7 still says “Six modality-specific BFS2 recipes,” but this page now lists seven.
> 
>  
> 
> <details>
> <summary>✏️ Proposed fix</summary>
> 
> ```diff
> -Six modality-specific BFS2 recipes, each pinned to one acquisition setup and one analysis goal. An interactive [progress board](board.html) lives alongside this page — drag a recipe between columns as you complete training; the board persists in `localStorage` and exports a markdown record on demand.
> +Seven modality-specific BFS2 recipes, each pinned to one acquisition setup and one analysis goal. An interactive [progress board](board.html) lives alongside this page — drag a recipe between columns as you complete training; the board persists in `localStorage` and exports a markdown record on demand.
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
> In `@docs/workflows/training/index.md` at line 7, Update the intro sentence that
> currently reads "Six modality-specific BFS2 recipes" to "Seven modality-specific
> BFS2 recipes" in the docs/workflows training index content; search for that
> exact phrase and replace it, and verify any other references or counts on the
> page (e.g., recipe list headers or summary lines) are updated to remain
> consistent.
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

Outside diff comments:
In `@docs/workflows/training/board.html`:
- Line 30: Update the lead paragraph copy in the board view: change the text
inside the <p class="lead"> element (in board.html) from “Six self-contained
recipes” to “Seven self-contained recipes” so the blurb matches the actual
number of cards on the board; ensure the rest of the sentence ("each pinned to
one acquisition modality...") remains unchanged.

In `@docs/workflows/training/index.md`:
- Line 7: Update the intro sentence that currently reads "Six modality-specific
BFS2 recipes" to "Seven modality-specific BFS2 recipes" in the docs/workflows
training index content; search for that exact phrase and replace it, and verify
any other references or counts on the page (e.g., recipe list headers or summary
lines) are updated to remain consistent.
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

**Run ID**: `468caa98-ef95-443e-bd92-3ac41451dbec`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 14a1556a3236552cb4122d73aec959f432f65d1b and cafb16f7bb650812db7262db5554c4fdeb063af6.

</details>

<details>
<summary>⛔ Files ignored due to path filters (1)</summary>

* `docs/workflows/training/configs/3d-spheroid-thickness-pipeline.csv` is excluded by `!**/*.csv`

</details>

<details>
<summary>📒 Files selected for processing (8)</summary>

* `CONTRIBUTING-WORKFLOWS.md`
* `README.md`
* `docs/workflows/training/3d-spheroid-thickness-pipeline.html`
* `docs/workflows/training/3d-spheroid-thickness-pipeline.md`
* `docs/workflows/training/board.html`
* `docs/workflows/training/index.md`
* `mkdocs.yml`
* `scripts/build_workflow_html.py`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

---

## Conversation

**@coderabbitai[bot]** (2026-05-10T22:18:29Z):

<!-- This is an auto-generated comment: summarize by coderabbit.ai -->
No actionable comments were generated in the recent review. 🎉

<details>
<summary>ℹ️ Recent review info</summary>

<details>
<summary>⚙️ Run configuration</summary>

**Configuration used**: Path: .coderabbit.yaml

**Review profile**: CHILL

**Plan**: Pro

**Run ID**: `32d24470-79ce-40cf-9046-0a2aa467b2e9`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 83432105a0622669f6173c04889d601edf7f6599 and fafea4c85d296bb01faadd4f306db0f83a39954b.

</details>

<details>
<summary>📒 Files selected for processing (2)</summary>

* `docs/workflows/training/board.html`
* `scripts/build_workflow_html.py`

</details>

<details>
<summary>✅ Files skipped from review due to trivial changes (1)</summary>

* docs/workflows/training/board.html

</details>

</details>

---


<!-- walkthrough_start -->

## Walkthrough

This PR adds a complete new training recipe for 3D spheroid thickness pipeline with VAST export, including build script registration, comprehensive markdown and generated HTML documentation, site navigation updates, and contributing guidelines refinements describing the workflow-addition process.

## Changes

**3D Spheroid Thickness Pipeline Recipe**

|Layer / File(s)|Summary|
|---|---|
|**Contributing Guidelines** <br> `CONTRIBUTING-WORKFLOWS.md`|Adds file-layout entries for `seg-cell-sorting-plugin` and `3d-spheroid-thickness-pipeline`; replaces footer guidance with always-on "Suggest changes" Issue Form and optional Discussions widget; adds "Adding a new generic workflow" and expands "Adding a new training recipe" with required metadata, content structure, TRAINING_RECIPES constraints, and `post_network_base`/`--network-base` notes; updates versioned releases, feedback channels, and adds `--check` verification guidance.|
|**Build Script Registration** <br> `scripts/build_workflow_html.py`|Registers `3d-spheroid-thickness-pipeline` in `TRAINING_RECIPES` with plugin-stage metadata and rationale for spheroid thickness metrics and OME‑Zarr → VAST export; updates Jinja `tojson` JSON options to emit UTF-8 literals and sort keys.|
|**Navigation & Template** <br> `mkdocs.yml`, `scripts/templates/training_index.html.j2`|Adds new MkDocs navigation item for the recipe and changes the training index lead to use `{{ recipes|length }}` for a dynamic count.|
|**Recipe Documentation — Markdown** <br> `docs/workflows/training/3d-spheroid-thickness-pipeline.md`|New Markdown page with frontmatter (modality, runtime/GPU), deliverables (metrics CSV, label volume, per-cell metrics, OME‑Zarr + VAST manifest), starter config reference, GUI walkthrough, CLI usage with `--network-base`, verification checklist, common pitfalls, and links to schemas/plugins.|
|**Generated HTML (changelog & feedback)** <br> `docs/workflows/training/3d-spheroid-thickness-pipeline.html`|Generated HTML mirror of the recipe including an on-page changelog entry (commit 5ebf7ad, 2026-05-10) and a "Living document" feedback link prefilled with page URL and commit.|
|**Training Board, Index, README** <br> `docs/workflows/training/board.html`, `docs/workflows/training/index.md`, `README.md`|Updates board header count to 7, adds a new recipe card and `recipes-json` entry, inserts a new row in the index "Recipes at a glance" table, and adds the new recipe to the README training table.|

## Estimated code review effort

🎯 3 (Moderate) | ⏱️ ~20 minutes

## Possibly related PRs

- [derekthirstrup/BFS#234](https://github.com/AllenCell/biofile-segmentation/pull/234): Overlaps on docs/footer and workflow feedback implementation and template/scripts edits related to prefilled workflow-feedback Issue Form.  
- [derekthirstrup/BFS#230](https://github.com/AllenCell/biofile-segmentation/pull/230): Adds foundational training recipe page system and TRAINING_RECIPES machinery that this PR extends with a new recipe entry.  
- [derekthirstrup/BFS#231](https://github.com/AllenCell/biofile-segmentation/pull/231): Related edits to CONTRIBUTING-WORKFLOWS.md and training recipe documentation content.

<!-- walkthrough_end -->

<!-- pre_merge_checks_walkthrough_start -->

<details>
<summary>🚥 Pre-merge checks | ✅ 4 | ❌ 1</summary>

### ❌ Failed checks (1 warning)

|     Check name    | Status     | Explanation                                                                                                                                                            | Resolution                                                                                                                                                        |
| :---------------: | :--------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Description check | ⚠️ Warning | The description covers the main objectives but lacks required template sections like Type of Change, Testing, Documentation checklist, and other standard PR metadata. | Add Type of Change (mark 'Documentation update' and 'New feature'), Testing section, and Documentation checklist to match the repository's PR template structure. |

<details>
<summary>✅ Passed checks (4 passed)</summary>

|         Check name         | Status   | Explanation                                                                                                                                  |
| :------------------------: | :------- | :------------------------------------------------------------------------------------------------------------------------------------------- |
|         Title check        | ✅ Passed | The title clearly describes the main change: adding a 3D spheroid thickness training recipe and updating workflow documentation scaffolding. |
|     Docstring Coverage     | ✅ Passed | No functions found in the changed files to evaluate docstring coverage. Skipping docstring coverage check.                                   |
|     Linked Issues check    | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                     |
| Out of Scope Changes check | ✅ Passed | Check skipped because no linked issues were found for this pull request.                                                                     |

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
