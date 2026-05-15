## Synced from personal-fork PR

- **Source PR:** https://github.com/AllenCell/biofile-segmentation/pull/230
- **Original author:** @derekthirstrup
- **Merged at:** 2026-05-10T17:51:14Z
- **Merge commit:** `ad42f0a1a5cab414728de6a09b3abef7319090d8`

---

## Original PR description

Adds docs/workflows/ with end-to-end walkthroughs for the five primary
BFS2 workflows: GUI-to-headless-batch, single-file pipeline, individual
stages and resume, direct CLI (no CSV), and the Python API and FastAPI
service. Each guide has parallel GUI and CLI tracks for both bench
scientists and computational users. Registers the new section in
mkdocs.yml and links from index.md and quickstart.md.

https://claude.ai/code/session_01GLaaKnjFjN7Cj1NiJhPG3S

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->
## Summary by CodeRabbit

* **Documentation**
  * Added a new "Step‑by‑Step Workflows" hub with five end‑to‑end guides, CLI/GUI tracks, verification checklists, troubleshooting, and many modality‑specific training recipes; updated quickstart, index, and README links.
* **Documentation UI**
  * Added generated standalone workflow HTML pages, a shared workflow stylesheet, interactive training board, feedback/suggest widgets, and training recipe pages.
* **Chores**
  * CI and release workflow updates to support automated HTML generation and versioned docs publishing; docs build tooling and documentation deps updated.

[![Review Change Stack](https://storage.googleapis.com/coderabbit_public_assets/review-stack-in-coderabbit-ui.svg)](https://app.coderabbit.ai/change-stack/derekthirstrup/BFS/pull/230)
<!-- end of auto-generated comment: release notes by coderabbit.ai -->

---

## Reviews on personal PR

### COMMENTED — @coderabbitai[bot] (2026-05-09T19:26:51Z)

**Actionable comments posted: 4**

<details>
<summary>🧹 Nitpick comments (1)</summary><blockquote>

<details>
<summary>docs/workflows/single-file-pipeline.md (1)</summary><blockquote>

`100-107`: _⚡ Quick win_

**Align code block style with markdownlint rule MD046.**

Static analysis reports code-block style mismatch at Line 100 and Line 139. Convert these fenced blocks to the expected style to keep docs lint-clean.

 

<details>
<summary>Proposed style-alignment diff</summary>

```diff
-```text
-/path/to/project/
-  preprocessed/Raw_Crop/experiment_017_S0/
-  segmented/Raw_Crop_3d_flows/experiment_017_S0_masks.tif
-  features/experiment_017_S0_features.parquet
-  tracked/experiment_017_S0_tracks.parquet
-  manifests/experiment_017_S0_manifest.yaml
-```
+    /path/to/project/
+      preprocessed/Raw_Crop/experiment_017_S0/
+      segmented/Raw_Crop_3d_flows/experiment_017_S0_masks.tif
+      features/experiment_017_S0_features.parquet
+      tracked/experiment_017_S0_tracks.parquet
+      manifests/experiment_017_S0_manifest.yaml
```

```diff
-```bash
-bfs pipeline \
-  --params-csv /tmp/bfs_sample_project/configs/processing_parameters.csv \
-  --input-path /data/bfs_sample/sample.nd2 \
-  --output-dir /tmp/bfs_sample_project \
-  --stages preprocess,segment,features,track \
-  --gpu
-```
+    bfs pipeline \
+      --params-csv /tmp/bfs_sample_project/configs/processing_parameters.csv \
+      --input-path /data/bfs_sample/sample.nd2 \
+      --output-dir /tmp/bfs_sample_project \
+      --stages preprocess,segment,features,track \
+      --gpu
```
</details>


Also applies to: 139-146

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@docs/workflows/single-file-pipeline.md` around lines 100 - 107, The markdown
uses fenced code blocks with language markers for the directory listing and the
CLI example (the blocks containing "/path/to/project/" and "bfs pipeline \")
which triggers MD046; replace those fenced blocks with indented code blocks
(four-space indent for each line) for both occurrences (also the similar block
at the second occurrence around the "bfs pipeline" example at lines ~139-146) so
the directory listing and the CLI example become indented code blocks without
the triple-backticks or language tags.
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
In `@docs/workflows/direct-cli.md`:
- Around line 122-127: Update the example command in the fenced code block to
use the correct flag name for tracking radius: replace the incorrect
--search-radius with --track-search-radius so it matches the rest of the docs
and the CLI implementation; verify the other flags (--masks-dir, --gap-frames,
--min-track-length) remain unchanged and that the example runs with the actual
CLI flag names.

In `@docs/workflows/gui-to-batch.md`:
- Around line 168-173: The troubleshooting text incorrectly mixes two command
modes; update the guidance around `bfs batch`, `--params-csv`, and positional
usage so it consistently reflects the repository's CLI semantics: either explain
the positional form (`bfs batch params.csv file_list.csv ...`) or clearly
document the alternate flag form (`--params-csv`) but do not state “ran without
`--params-csv`” if the guide uses positional args; also clarify the alternate
CSV settings by keeping `input_mode=CSV File of Paths` and
`file_list_csv=/abs/path/to/file_list.csv` as the correct saved-CSV keys and
revise the two bullets so they present mutually exclusive, non-conflicting
recovery steps for `bfs batch` and Direct CLI.

In `@docs/workflows/individual-stages-resume.md`:
- Line 55: Replace the placeholder markdown link [Visualize](#) with a real
target URL or internal anchor pointing to the Visualize documentation (for
example change to [Visualize](<actual-page-or-anchor>) or an appropriate section
anchor like [Visualize](`#visualize`)); locate the line containing "Inspect the
output (the page shows previews when available; for full inspection use
[Visualize](#) or napari)" and update the link target so it navigates to the
correct Visualize page or section.

In `@docs/workflows/single-file-pipeline.md`:
- Line 137: Replace the user-facing TODO that references
"/data/bfs_sample/sample.nd2" in the runnable sample section with a concrete,
runnable example or non-path fallback text: either insert the final canonical
sample path/URL or change the sentence to instruct users to "replace with your
local sample file or a published sample URL" so the "Try it" path is complete;
update the placeholder line's text accordingly (search for the exact string
"/data/bfs_sample/sample.nd2" to locate the spot).

---

Nitpick comments:
In `@docs/workflows/single-file-pipeline.md`:
- Around line 100-107: The markdown uses fenced code blocks with language
markers for the directory listing and the CLI example (the blocks containing
"/path/to/project/" and "bfs pipeline \") which triggers MD046; replace those
fenced blocks with indented code blocks (four-space indent for each line) for
both occurrences (also the similar block at the second occurrence around the
"bfs pipeline" example at lines ~139-146) so the directory listing and the CLI
example become indented code blocks without the triple-backticks or language
tags.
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

**Run ID**: `78adadad-52da-453c-9ae1-71a9858a8937`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between b4f45a2ee732132c594eba8300352df3667951a1 and 300e64e40b712b2a7ade93e1ce23e210af379205.

</details>

<details>
<summary>📒 Files selected for processing (9)</summary>

* `docs/index.md`
* `docs/quickstart.md`
* `docs/workflows/direct-cli.md`
* `docs/workflows/gui-to-batch.md`
* `docs/workflows/index.md`
* `docs/workflows/individual-stages-resume.md`
* `docs/workflows/python-api-and-service.md`
* `docs/workflows/single-file-pipeline.md`
* `mkdocs.yml`

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

### COMMENTED — @derekthirstrup (2026-05-10T15:50:09Z)

_(no review body)_

### COMMENTED — @derekthirstrup (2026-05-10T15:50:12Z)

_(no review body)_

### COMMENTED — @derekthirstrup (2026-05-10T15:50:13Z)

_(no review body)_

### COMMENTED — @derekthirstrup (2026-05-10T15:50:17Z)

_(no review body)_

### COMMENTED — @coderabbitai[bot] (2026-05-10T15:50:26Z)

_(no review body)_

### COMMENTED — @coderabbitai[bot] (2026-05-10T15:50:26Z)

_(no review body)_

### COMMENTED — @coderabbitai[bot] (2026-05-10T15:50:31Z)

_(no review body)_

### COMMENTED — @coderabbitai[bot] (2026-05-10T15:50:44Z)

_(no review body)_

### COMMENTED — @coderabbitai[bot] (2026-05-10T15:58:23Z)

**Actionable comments posted: 14**

<details>
<summary>♻️ Duplicate comments (1)</summary><blockquote>

<details>
<summary>docs/workflows/direct-cli.md (1)</summary><blockquote>

`122-126`: _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_

**Use the correct tracking radius flag in the standalone `bfs track` example.**

The command uses `--search-radius`, but this page maps the tracking parameter to `--track-search-radius`. This mismatch can cause command failure or ignored input when users copy-paste.

   

<details>
<summary>Suggested doc fix</summary>

```diff
         bfs track \
           --masks-dir /path/to/project/segmented/Raw_Crop_3d_flows \
-          --search-radius 50 \
+          --track-search-radius 50 \
           --gap-frames 2 \
           --min-track-length 3 \
           --output-dir /path/to/project \
           --gpu
```
</details>

```shell
#!/bin/bash
# Verify inconsistent flag usage in this doc file.
rg -n --fixed-strings -- '--track-search-radius' docs/workflows/direct-cli.md
rg -n --fixed-strings -- '--search-radius' docs/workflows/direct-cli.md
```

As per coding guidelines, `**/*`: Review this code thoroughly for correctness, performance, and best practices.

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@docs/workflows/direct-cli.md` around lines 122 - 126, The example under the
`bfs track` invocation uses the wrong flag `--search-radius`; update it to the
canonical `--track-search-radius` (or vice versa if the CLI was changed) so the
doc matches the actual CLI mapping; locate the `bfs track` example and replace
`--search-radius 50` with `--track-search-radius 50` and ensure all other
occurrences in the docs consistently use the same flag (`--track-search-radius`
vs `--search-radius`) so copy-pasted commands work.
```

</details>

</blockquote></details>

</blockquote></details>

<details>
<summary>🧹 Nitpick comments (1)</summary><blockquote>

<details>
<summary>scripts/build_workflow_html.py (1)</summary><blockquote>

`393-406`: _💤 Low value_

**Consider specifying explicit encoding for file I/O.**

`read_text()` and `write_text()` without an `encoding` argument use the system default, which may vary across platforms. For a CI script expected to run in different environments, explicitly specifying `encoding="utf-8"` improves consistency.



<details>
<summary>♻️ Proposed fix for explicit encoding</summary>

```diff
-        existing = out_path.read_text() if out_path.exists() else None
+        existing = out_path.read_text(encoding="utf-8") if out_path.exists() else None
         if existing == html:
             print(f"unchanged: {out_path.relative_to(REPO_ROOT)}")
             continue
         ...
         out_path.parent.mkdir(parents=True, exist_ok=True)
-        out_path.write_text(html)
+        out_path.write_text(html, encoding="utf-8")
```

Similarly, update `md_path.read_text()` on line 272 and `MANIFEST_PATH.read_text()` on line 87.
</details>

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@scripts/build_workflow_html.py` around lines 393 - 406, The file I/O uses
read_text() and write_text() without an encoding which can vary by platform;
update all uses to explicitly pass encoding="utf-8" — specifically change the
calls in the loop (out_path.read_text(), out_path.write_text(html)), and also
update md_path.read_text() and MANIFEST_PATH.read_text() elsewhere in the script
to use encoding="utf-8" so reads and writes are consistent across environments.
```

</details>

</blockquote></details>

</blockquote></details>

<details>
<summary>🤖 Prompt for all review comments with AI agents</summary>

````
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

Inline comments:
In @.github/workflows/build-workflow-html.yml:
- Around line 25-27: The current workflow grants broad write permissions via the
permissions: contents: write setting; change it to least-privilege by setting
permissions: contents: read for the default workflow, then extract the step/job
that performs the main-branch drift-commit into a separate job that sets
permissions: contents: write and runs only on main pushes using the condition
if: github.event_name == 'push' && github.ref == 'refs/heads/main'; locate the
existing permissions: contents entry and the "main-branch commit" step/job in
the workflow and apply this split so PR runs have only read access while
main-branch commits retain write access.
- Around line 57-58: The workflow step named "Install build deps" currently runs
an unpinned install ("pip install Markdown Jinja2 PyYAML"); change it to install
from the pinned requirements file instead (e.g., replace that run command with
"pip install -r requirements.txt" or the repository's pinned deps file) so the
HTML build uses deterministic, version-pinned packages (matching the existing
Markdown>=3.4, Jinja2>=3.1, PyYAML>=6.0 entries).

In `@CONTRIBUTING-WORKFLOWS.md`:
- Line 118: Replace the branch-specific PR instruction that references the
temporary branch name "claude/draft-bfs-workflow-docs-d3OKs" in the "**Pull
requests**: direct edits via the **Suggest an edit** button..." line with a
generic target such as the repository's default branch (e.g., "main" or "default
branch") or instruct contributors to open PRs against the current documentation
branch; update the sentence so it no longer names the stale branch and instead
directs contributors to target the repository's default branch or follow the
normal PR flow.
- Around line 20-42: Add a language identifier to the fenced code block that
contains the directory tree to satisfy MD040: replace the opening triple
backticks for that tree block with a language-labeled fence (e.g., ```text) so
the block starts with ```text and the closing fence remains ```, updating the
fenced block in the CONTRIBUTING-WORKFLOWS.md file that contains the
docs/workflows/ tree listing.

In `@docs/workflows/_assets/training.js`:
- Around line 204-209: The code uses state[r.slug] directly as col which can be
a stale/invalid key so counts and pts are incremented under that invalid key;
normalize the column first by checking if the value exists in colBodies and
fallback to "not-started" before using it. Update the block around
recipes.forEach to compute a normalized col (e.g., let raw = state[r.slug]; let
col = colBodies[raw] ? raw : "not-started"), then derive body = colBodies[col]
and increment counts[col] and pts[col] using that normalized col; reference
symbols: recipes, state, colBodies, counts, pts, RUNTIME_PTS, makeCard.
- Around line 311-338: The code marks a recipe submitted before confirming
window.open succeeded, causing incorrect state when popups are blocked; change
the flow in the modalSubmit click handler so you first build the URL/params and
call window.open (capture its return value, e.g., const win = window.open(...));
only if win is truthy then set state[slug] = "submitted", call saveState(),
clear pendingSubmitSlug, remove the modalBackdrop class, and call render(); if
window.open returns null/undefined, do not update state—keep the modal open (or
show a brief alert/notification) so the user can retry.

In `@docs/workflows/_assets/workflow.css`:
- Around line 29-31: The CSS custom properties --serif, --sans, and --mono
violate value-keyword-case; fix them by lowercasing all generic family and
keyword tokens and removing stray leading spaces (e.g., change "--serif:
ui-serif, Georgia, "Times New Roman", serif;" to use lowercase keywords like
ui-serif and serif, change "--sans:  system-ui, -apple-system, "Segoe UI",
Roboto, sans-serif;" to remove the extra space and ensure system-ui and
sans-serif are lowercase, and change "--mono:  ui-monospace, "SF Mono", Menlo,
Consolas, monospace;" to use ui-monospace and monospace in lowercase). Ensure
only the generic keyword tokens are lowercased (leave quoted font names as
needed).

In `@docs/workflows/gui-to-batch.md`:
- Around line 196-199: The doc shows writing
/tmp/bfs_sample_project/paths_csv/file_list.csv with an echo command but doesn't
ensure the paths_csv directory exists; update the instructions around the echo
snippet to first create the directory (/tmp/bfs_sample_project/paths_csv) using
mkdir -p (or equivalent) before running the echo that writes file_list.csv so
the write cannot fail on a clean setup.

In `@docs/workflows/individual-stages-resume.html`:
- Line 27: Links in the generated workflow HTML point to .md files (e.g.,
href="single-file-pipeline.md" and href="gui-to-batch.md") which break
navigation in standalone HTML; update the generator/template to emit .html
targets for cross-links instead of .md (replace occurrences like
"single-file-pipeline.md" and "gui-to-batch.md" with "single-file-pipeline.html"
and "gui-to-batch.html"), and apply the same change for the other reported
occurrences (lines referenced as 116, 205, 277-278) so all workflow HTML pages
consistently use .html links.

In `@docs/workflows/python-api-and-service.md`:
- Around line 41-45: The examples for SegmentationRequest pass output_dir as a
stage subdirectory; update them to use the documented project-root layout
instead. For each SegmentationRequest (identify by the constructor call and
parameters input_path, channel, output_dir, model_type), change output_dir from
a stage-specific path like "/path/to/project/preprocessed/..." to a project-root
path like "/path/to/project/segmented/..." (e.g., move "Raw_Crop_3d_flows" under
the project root segmented folder) and apply the same replacement to the other
occurrences referenced in the doc so all examples consistently reflect the
project-root layout.

In `@docs/workflows/training/board.html`:
- Line 22: The filter-clear button with id="filterBadge" and class
"filter-active" is currently empty and has no accessible name; add an accessible
label by giving that button an aria-label (e.g., aria-label="Clear filters") or
an aria-labelledby that points to a visible or visually-hidden element providing
the text, so screen readers announce the control; ensure the chosen label
clearly describes the action (e.g., "Clear filters") and remove reliance on
title-only solutions.
- Line 14: In the breadcrumb in board.html, locate the anchor whose href is
currently "index.html" (the breadcrumb link for “Step-by-step Workflows”) and
change its target to point one level up (e.g., "../index.html" or the absolute
"/docs/workflows/index.html") so it links to the workflows index rather than
docs/workflows/training/index.html.

In `@docs/workflows/training/seg-cell-sorting-plugin.html`:
- Around line 76-82: The gate JSON example is currently inline and needs to be a
real preformatted JSON code block: replace the inline <code>...json...</code>
segment in the "Plugins — enable cell_sorting" list item with a fenced code
block using language-json (or a <pre><code
class="language-json">...</code></pre> in the HTML), containing the JSON array
shown (use raw JSON with > and <= characters rather than HTML entities), then
regenerate the HTML so the example renders as a readable, copyable JSON block.

In `@scripts/build_workflow_html.py`:
- Around line 84-94: The get_version function currently calls
json.loads(MANIFEST_PATH.read_text()) without handling malformed JSON; wrap the
json.loads call in a try/except catching json.JSONDecodeError (importing
JSONDecodeError if needed) and on exception fall back to returning "dev" (same
as the existing final return) so the script doesn't crash when
.release-please-manifest.json is invalid; keep using MANIFEST_PATH and the
existing dict-handling logic inside the try block.

---

Duplicate comments:
In `@docs/workflows/direct-cli.md`:
- Around line 122-126: The example under the `bfs track` invocation uses the
wrong flag `--search-radius`; update it to the canonical `--track-search-radius`
(or vice versa if the CLI was changed) so the doc matches the actual CLI
mapping; locate the `bfs track` example and replace `--search-radius 50` with
`--track-search-radius 50` and ensure all other occurrences in the docs
consistently use the same flag (`--track-search-radius` vs `--search-radius`) so
copy-pasted commands work.

---

Nitpick comments:
In `@scripts/build_workflow_html.py`:
- Around line 393-406: The file I/O uses read_text() and write_text() without an
encoding which can vary by platform; update all uses to explicitly pass
encoding="utf-8" — specifically change the calls in the loop
(out_path.read_text(), out_path.write_text(html)), and also update
md_path.read_text() and MANIFEST_PATH.read_text() elsewhere in the script to use
encoding="utf-8" so reads and writes are consistent across environments.
````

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

**Run ID**: `46794b5f-1c96-437d-bec0-30db37b8e0bb`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between 300e64e40b712b2a7ade93e1ce23e210af379205 and b7d21d87aba036d175690500798fa57474e40037.

</details>

<details>
<summary>⛔ Files ignored due to path filters (6)</summary>

* `docs/workflows/training/configs/40x-spinning-disk-seg-track.csv` is excluded by `!**/*.csv`
* `docs/workflows/training/configs/fixed-cell-immunostain.csv` is excluded by `!**/*.csv`
* `docs/workflows/training/configs/lls-seg-track.csv` is excluded by `!**/*.csv`
* `docs/workflows/training/configs/mitotic-classification.csv` is excluded by `!**/*.csv`
* `docs/workflows/training/configs/seg-cell-sorting-plugin.csv` is excluded by `!**/*.csv`
* `docs/workflows/training/configs/zeiss-20x-labelfree-epithelium.csv` is excluded by `!**/*.csv`

</details>

<details>
<summary>📒 Files selected for processing (39)</summary>

* `.github/workflows/build-workflow-html.yml`
* `.github/workflows/docs.yml`
* `.github/workflows/release-please.yml`
* `.gitignore`
* `CONTRIBUTING-WORKFLOWS.md`
* `README.md`
* `docs/workflows/_assets/training.js`
* `docs/workflows/_assets/workflow.css`
* `docs/workflows/direct-cli.html`
* `docs/workflows/direct-cli.md`
* `docs/workflows/gui-to-batch.html`
* `docs/workflows/gui-to-batch.md`
* `docs/workflows/index.md`
* `docs/workflows/individual-stages-resume.html`
* `docs/workflows/individual-stages-resume.md`
* `docs/workflows/python-api-and-service.html`
* `docs/workflows/python-api-and-service.md`
* `docs/workflows/single-file-pipeline.html`
* `docs/workflows/single-file-pipeline.md`
* `docs/workflows/training/40x-spinning-disk-seg-track.html`
* `docs/workflows/training/40x-spinning-disk-seg-track.md`
* `docs/workflows/training/board.html`
* `docs/workflows/training/fixed-cell-immunostain.html`
* `docs/workflows/training/fixed-cell-immunostain.md`
* `docs/workflows/training/index.md`
* `docs/workflows/training/lls-seg-track.html`
* `docs/workflows/training/lls-seg-track.md`
* `docs/workflows/training/mitotic-classification.html`
* `docs/workflows/training/mitotic-classification.md`
* `docs/workflows/training/seg-cell-sorting-plugin.html`
* `docs/workflows/training/seg-cell-sorting-plugin.md`
* `docs/workflows/training/zeiss-20x-labelfree-epithelium.html`
* `docs/workflows/training/zeiss-20x-labelfree-epithelium.md`
* `install/requirements/requirements-docs.txt`
* `mkdocs.yml`
* `pyproject.toml`
* `scripts/build_workflow_html.py`
* `scripts/templates/training_index.html.j2`
* `scripts/templates/workflow.html.j2`

</details>

<details>
<summary>✅ Files skipped from review due to trivial changes (13)</summary>

* .gitignore
* README.md
* pyproject.toml
* install/requirements/requirements-docs.txt
* docs/workflows/training/lls-seg-track.html
* docs/workflows/training/mitotic-classification.html
* docs/workflows/python-api-and-service.html
* docs/workflows/training/zeiss-20x-labelfree-epithelium.md
* docs/workflows/training/40x-spinning-disk-seg-track.md
* docs/workflows/index.md
* docs/workflows/training/index.md
* docs/workflows/training/seg-cell-sorting-plugin.md
* docs/workflows/gui-to-batch.html

</details>

<details>
<summary>🚧 Files skipped from review as they are similar to previous changes (1)</summary>

* mkdocs.yml

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

### COMMENTED — @coderabbitai[bot] (2026-05-10T16:22:27Z)

**Actionable comments posted: 4**

<details>
<summary>♻️ Duplicate comments (2)</summary><blockquote>

<details>
<summary>docs/workflows/python-api-and-service.md (1)</summary><blockquote>

`45-49`: _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_

**Use a project-root `output_dir` consistently in both segmentation examples.**

Line 48 and Line 184 currently pass a stage subdirectory, while Line 247 says API/service follow the shared project-root layout. This inconsistency will confuse users and can lead to nested output paths.

<details>
<summary>📌 Suggested doc fix</summary>

```diff
 request = SegmentationRequest(
     input_path=Path("/path/to/project/preprocessed/Raw_Crop/experiment_001_S0"),
     channel="H2B",
-    output_dir=Path("/path/to/project/segmented/Raw_Crop_3d_flows"),
+    output_dir=Path("/path/to/project"),
     model_type="cpsam",
```

```diff
   -d '{
     "input_path": "/path/to/project/preprocessed/Raw_Crop/experiment_001_S0",
     "channel": "H2B",
-    "output_dir": "/path/to/project/segmented/Raw_Crop_3d_flows",
+    "output_dir": "/path/to/project",
     "model_type": "cpsam",
```
</details>

As per coding guidelines, `**/*`: Review this code thoroughly for correctness, performance, and best practices.
  


Also applies to: 179-185, 247-247

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@docs/workflows/python-api-and-service.md` around lines 45 - 49, The
SegmentationRequest examples use a stage subdirectory for output_dir which
contradicts the API/service's shared project-root layout; update the examples
that construct SegmentationRequest (the instance using input_path, channel,
output_dir, model_type) to pass the project root (e.g.,
Path("/path/to/project")) as output_dir instead of a stage-specific subfolder so
both segmentation examples and the API/service example use the same project-root
output_dir convention; ensure any downstream text that references output paths
reflects this unified layout.
```

</details>

</blockquote></details>
<details>
<summary>docs/workflows/gui-to-batch.md (1)</summary><blockquote>

`200-202`: _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_

**Create `paths_csv/` before redirecting into `file_list.csv`.**

On a clean setup this redirection fails because `/tmp/bfs_sample_project/paths_csv` may not exist yet.

<details>
<summary>Suggested fix</summary>

```diff
+mkdir -p /tmp/bfs_sample_project/paths_csv
 echo "path
 /data/bfs_sample/sample.nd2" > /tmp/bfs_sample_project/paths_csv/file_list.csv
```
</details>

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@docs/workflows/gui-to-batch.md` around lines 200 - 202, The example writes to
paths_csv/file_list.csv without ensuring the paths_csv directory exists; before
redirecting into file_list.csv create the directory (e.g., call mkdir -p for the
paths_csv directory under /tmp/bfs_sample_project) so that the redirect to
file_list.csv succeeds on a clean setup.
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
In `@docs/workflows/python-api-and-service.md`:
- Around line 171-174: Update the health-check example response in the
documentation (the curl snippet showing the /health endpoint) to reflect the
current project version; replace the stale "2.0.0" string with "2.10.0" in the
response JSON so the example in python-api-and-service.md accurately shows
{"status":"healthy","version":"2.10.0"}.

In `@docs/workflows/single-file-pipeline.html`:
- Around line 220-240: The "Leave feedback" CTA and the suggest form are
pointing to a non-existent Discussions category; update the feedback block
(section class "feedback suggest", the anchor whose text is "Leave feedback" and
the form with id "suggest-form" and data-slug="single-file-pipeline") to be
hidden or to fall back when Discussions are disabled: add a feature flag check
(e.g. enableDiscussions) around rendering that section or replace the
discussions href with the existing edit/issue links and disable the form submit
handler so it doesn't navigate to the broken Discussions URL; ensure the anchor
and form behavior is gated so the "Leave feedback" button and form submit no
longer point at the discussions URL when the Discussions category is not
enabled.

In `@scripts/build_workflow_html.py`:
- Around line 336-342: The code only strips a source H1 when meta.get("title")
is missing, causing duplicate H1s when frontmatter provides title; change the
logic in the block that inspects body_lines so that it always removes the first
line if it starts with "# " (assigning it to title only when title is falsy).
Specifically, in the section using variables title, meta, body_md, body_lines
and md_path, detect the leading "# " unconditionally, remove that line from
body_md (body_md = "\n".join(body_lines[1:]).lstrip("\n")), and only set title =
body_lines[0][2:].strip() when title is not already present.
- Around line 127-145: The tab-processing currently injects raw Markdown into
HTML <details> in strip_mkdocs_admonitions (see md_text, tab_lines, tab_label,
flush_tab), which prevents Python‑Markdown from rendering inside the details;
change the logic so you first render the tab body with the Markdown renderer
(call the same markdown render function used for the full document on
"\n".join(tab_lines) after dedenting) and then wrap that rendered HTML with
"<details...><summary>...</summary>...</details>" when appending to out_lines.
Also fix H1 deduplication: wherever the title/frontmatter check is performed
(the meta/title extraction code that currently only strips the leading "# " when
not meta.get("title")), always remove the leading top-level H1 from the document
body if meta.get("title") is present so the template does not emit two <h1>
elements.

---

Duplicate comments:
In `@docs/workflows/gui-to-batch.md`:
- Around line 200-202: The example writes to paths_csv/file_list.csv without
ensuring the paths_csv directory exists; before redirecting into file_list.csv
create the directory (e.g., call mkdir -p for the paths_csv directory under
/tmp/bfs_sample_project) so that the redirect to file_list.csv succeeds on a
clean setup.

In `@docs/workflows/python-api-and-service.md`:
- Around line 45-49: The SegmentationRequest examples use a stage subdirectory
for output_dir which contradicts the API/service's shared project-root layout;
update the examples that construct SegmentationRequest (the instance using
input_path, channel, output_dir, model_type) to pass the project root (e.g.,
Path("/path/to/project")) as output_dir instead of a stage-specific subfolder so
both segmentation examples and the API/service example use the same project-root
output_dir convention; ensure any downstream text that references output paths
reflects this unified layout.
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

**Run ID**: `dc80ab25-53ba-42ed-9a13-2a42af9086f7`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between b7d21d87aba036d175690500798fa57474e40037 and b158beeb34fe28fa218debe950035291622ed799.

</details>

<details>
<summary>📒 Files selected for processing (30)</summary>

* `README.md`
* `docs/workflows/direct-cli.html`
* `docs/workflows/direct-cli.md`
* `docs/workflows/gui-to-batch.html`
* `docs/workflows/gui-to-batch.md`
* `docs/workflows/home.html`
* `docs/workflows/index.md`
* `docs/workflows/individual-stages-resume.html`
* `docs/workflows/individual-stages-resume.md`
* `docs/workflows/python-api-and-service.html`
* `docs/workflows/python-api-and-service.md`
* `docs/workflows/single-file-pipeline.html`
* `docs/workflows/single-file-pipeline.md`
* `docs/workflows/training/40x-spinning-disk-seg-track.html`
* `docs/workflows/training/40x-spinning-disk-seg-track.md`
* `docs/workflows/training/fixed-cell-immunostain.html`
* `docs/workflows/training/fixed-cell-immunostain.md`
* `docs/workflows/training/index.md`
* `docs/workflows/training/lls-seg-track.html`
* `docs/workflows/training/lls-seg-track.md`
* `docs/workflows/training/mitotic-classification.html`
* `docs/workflows/training/mitotic-classification.md`
* `docs/workflows/training/seg-cell-sorting-plugin.html`
* `docs/workflows/training/seg-cell-sorting-plugin.md`
* `docs/workflows/training/zeiss-20x-labelfree-epithelium.html`
* `docs/workflows/training/zeiss-20x-labelfree-epithelium.md`
* `install/requirements/requirements-docs.txt`
* `pyproject.toml`
* `scripts/build_workflow_html.py`
* `scripts/templates/workflow.html.j2`

</details>

<details>
<summary>✅ Files skipped from review due to trivial changes (12)</summary>

* README.md
* docs/workflows/home.html
* docs/workflows/training/40x-spinning-disk-seg-track.md
* docs/workflows/training/fixed-cell-immunostain.html
* docs/workflows/index.md
* docs/workflows/training/lls-seg-track.md
* docs/workflows/training/index.md
* docs/workflows/training/zeiss-20x-labelfree-epithelium.md
* docs/workflows/python-api-and-service.html
* docs/workflows/direct-cli.html
* install/requirements/requirements-docs.txt
* docs/workflows/gui-to-batch.html

</details>

<details>
<summary>🚧 Files skipped from review as they are similar to previous changes (4)</summary>

* scripts/templates/workflow.html.j2
* docs/workflows/training/mitotic-classification.html
* docs/workflows/training/seg-cell-sorting-plugin.md
* docs/workflows/training/seg-cell-sorting-plugin.html

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

### COMMENTED — @coderabbitai[bot] (2026-05-10T16:41:24Z)

**Actionable comments posted: 3**

<details>
<summary>♻️ Duplicate comments (1)</summary><blockquote>

<details>
<summary>docs/workflows/_assets/workflow.css (1)</summary><blockquote>

`29-31`: _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_

**Resolve remaining stylelint `value-keyword-case` failures in font stacks.**

These tokens are still tripping stylelint; quoting named fonts is a clean fix that preserves casing and avoids lint errors.

  
<details>
<summary>Suggested fix</summary>

```diff
-  --serif: ui-serif, Georgia, "Times New Roman", serif;
-  --sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
-  --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
+  --serif: ui-serif, "Georgia", "Times New Roman", serif;
+  --sans: system-ui, -apple-system, "Segoe UI", "Roboto", sans-serif;
+  --mono: ui-monospace, "SF Mono", "Menlo", "Consolas", monospace;
```
</details>

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@docs/workflows/_assets/workflow.css` around lines 29 - 31, The font stacks in
the CSS custom properties (--serif, --sans, --mono) are tripping stylelint
value-keyword-case; fix by quoting any named font families and multi-word names
(e.g., "Georgia", "Times New Roman", "SF Mono", "Menlo", "Consolas") in those
variables so casing is preserved and lint passes, leaving generic keywords
(serif, sans-serif, monospace, system-ui) unquoted.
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
In `@docs/workflows/_assets/workflow.css`:
- Around line 5-8: The stylesheet header contains an environment-specific
absolute path ("/root/.claude/plans/i-need-to-have-drifting-waffle.md"); replace
that machine-local reference with a repository-relative design note so the
comment is portable. Edit the header comment in workflow.css (the top comment
block that references the three reference pages) to remove the absolute path and
instead point to a repo-relative note (for example:
"docs/design/reference-mapping.md" or similar), keeping the explanatory sentence
about page-by-page mapping intact.

In `@docs/workflows/single-file-pipeline.html`:
- Around line 82-124: The CLI examples currently rendered as inline <code>
inside <p> (e.g., the "bfs pipeline ..." command blocks) need to be converted
into proper block code so multiline commands preserve formatting: replace
occurrences of <p><code>bash ... </code></p> with <pre><code
class="language-bash">...</code></pre> for each CLI snippet in the details
section (look for the "bfs pipeline" examples and the
--params-csv/--input-path/--output-dir variants) so they render as fenced block
code and support copy/paste.

In `@scripts/build_workflow_html.py`:
- Around line 111-115: The YAML frontmatter loader can return non-dict types
which later cause AttributeError in render_workflow_page when calling
meta.get(...); after calling yaml.safe_load(raw) (the code setting meta =
yaml.safe_load(raw) or {}), validate that meta is a mapping and otherwise
replace it with an empty dict so render_workflow_page always receives a
dict-like meta object; update the loader that assigns meta (and the except block
if desired) to ensure meta is an instance of dict (or collections.abc.Mapping)
before returning.

---

Duplicate comments:
In `@docs/workflows/_assets/workflow.css`:
- Around line 29-31: The font stacks in the CSS custom properties (--serif,
--sans, --mono) are tripping stylelint value-keyword-case; fix by quoting any
named font families and multi-word names (e.g., "Georgia", "Times New Roman",
"SF Mono", "Menlo", "Consolas") in those variables so casing is preserved and
lint passes, leaving generic keywords (serif, sans-serif, monospace, system-ui)
unquoted.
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

**Run ID**: `8df9b201-2737-4aca-8556-530035f91018`

</details>

<details>
<summary>📥 Commits</summary>

Reviewing files that changed from the base of the PR and between b158beeb34fe28fa218debe950035291622ed799 and c6c3a41a07869ab4003f4b22691bf22b17e1dd27.

</details>

<details>
<summary>📒 Files selected for processing (22)</summary>

* `.github/workflows/build-workflow-html.yml`
* `CONTRIBUTING-WORKFLOWS.md`
* `docs/workflows/_assets/training.js`
* `docs/workflows/_assets/workflow.css`
* `docs/workflows/direct-cli.html`
* `docs/workflows/gui-to-batch.html`
* `docs/workflows/gui-to-batch.md`
* `docs/workflows/home.html`
* `docs/workflows/individual-stages-resume.html`
* `docs/workflows/python-api-and-service.html`
* `docs/workflows/python-api-and-service.md`
* `docs/workflows/single-file-pipeline.html`
* `docs/workflows/training/40x-spinning-disk-seg-track.html`
* `docs/workflows/training/board.html`
* `docs/workflows/training/fixed-cell-immunostain.html`
* `docs/workflows/training/lls-seg-track.html`
* `docs/workflows/training/mitotic-classification.html`
* `docs/workflows/training/seg-cell-sorting-plugin.html`
* `docs/workflows/training/seg-cell-sorting-plugin.md`
* `docs/workflows/training/zeiss-20x-labelfree-epithelium.html`
* `scripts/build_workflow_html.py`
* `scripts/templates/training_index.html.j2`

</details>

<details>
<summary>✅ Files skipped from review due to trivial changes (8)</summary>

* CONTRIBUTING-WORKFLOWS.md
* docs/workflows/training/seg-cell-sorting-plugin.html
* docs/workflows/direct-cli.html
* docs/workflows/gui-to-batch.html
* docs/workflows/home.html
* docs/workflows/individual-stages-resume.html
* docs/workflows/training/seg-cell-sorting-plugin.md
* docs/workflows/python-api-and-service.html

</details>

<details>
<summary>🚧 Files skipped from review as they are similar to previous changes (5)</summary>

* docs/workflows/training/board.html
* docs/workflows/training/zeiss-20x-labelfree-epithelium.html
* docs/workflows/training/mitotic-classification.html
* docs/workflows/_assets/training.js
* docs/workflows/training/fixed-cell-immunostain.html

</details>

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

### COMMENTED — @coderabbitai[bot] (2026-05-10T16:49:58Z)

**Actionable comments posted: 11**

<details>
<summary>♻️ Duplicate comments (5)</summary><blockquote>

<details>
<summary>docs/workflows/single-file-pipeline.html (2)</summary><blockquote>

`215-266`: _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_

**Disable the Discussions-based feedback UI until `workflow-feedback` exists.**

The PR follow-up still lists GitHub Discussions / `workflow-feedback` as out of scope, but both the “Leave feedback” CTA and the submit handler still point there. That leaves two broken feedback paths on the page.

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@docs/workflows/single-file-pipeline.html` around lines 215 - 266, The
Discussions-based feedback UI is still active though the workflow-feedback
discussion category doesn't exist; disable it by removing or hiding the "Leave
feedback" anchor (the <a> whose href contains
"discussions/new?category=workflow-feedback") and short-circuit the suggest-form
submit handler (element id "suggest-form") so it no longer opens GitHub
Discussions: update the form submit listener to either disable the button and
show a notice or change the URL params to point to a supported path (e.g.,
issues/new) — modify the code that builds params (the variable params and
window.open call) and the anchor href to prevent sending users to the
non-existent discussion category.
```

</details>

---

`82-124`: _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_

**Keep these CLI examples as block code inside `<details>`.**

They are still emitted as inline `<code>` inside `<p>`, so the browser collapses the multiline formatting and copy/paste picks up the stray `bash` token. As rendered, these commands are not safe to run directly.

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@docs/workflows/single-file-pipeline.html` around lines 82 - 124, The inline
CLI examples (the multiple occurrences of the "bfs pipeline" command and flags
like --params-csv, --input-path, --save-params-csv, --stages, --gpu, and the
head -10 example) are wrapped in <p><code>…</code></p> which collapses multiline
formatting; move each multiline example into a collapsible block using
<details><summary>Example</summary><pre><code
class="language-bash">...</code></pre></details> (or equivalent block-level
markup) so the bash shebang/token is not rendered inline and the commands remain
copy-pastable and preserved as block code. Ensure every instance (the head -10
example, the run pipeline examples, the override example, the save-params-csv
example, and the remote inputs example) is replaced with this block-style
structure.
```

</details>

</blockquote></details>
<details>
<summary>docs/workflows/_assets/workflow.css (2)</summary><blockquote>

`5-8`: _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_

**Remove machine-local path from stylesheet header comments.**

The `/root/.claude/plans/i-need-to-have-drifting-waffle.md` path is environment-specific and not meaningful to repository consumers.




<details>
<summary>Suggested fix</summary>

```diff
- * Design system locked to the three reference pages from
- * https://thariqs.github.io/html-effectiveness/ — see
- * /root/.claude/plans/i-need-to-have-drifting-waffle.md for the
- * page-by-page mapping.
+ * Design system locked to the three reference pages from
+ * https://thariqs.github.io/html-effectiveness/ — see repository
+ * docs for the page-by-page design mapping.
```
</details>

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@docs/workflows/_assets/workflow.css` around lines 5 - 8, The stylesheet
header comment includes a machine-local path
(/root/.claude/plans/i-need-to-have-drifting-waffle.md) which is
environment-specific; remove that absolute path from the comment in
docs/workflows/_assets/workflow.css (the header comment block at the top of the
file) and either delete the line or replace it with a repository-relative or
generic reference (for example "see design notes" or a relative docs path) so
the header contains only meaningful, non-machine-specific information.
```

</details>

---

`29-31`: _⚠️ Potential issue_ | _🟡 Minor_ | _⚡ Quick win_

**Stylelint `value-keyword-case` violations persist.**

Static analysis still flags capitalized font keywords. The previous review indicated these were addressed in commit c6c3a41, but the current code still contains `Georgia`, `Roboto`, `Menlo`, and `Consolas` in capital case.




<details>
<summary>Suggested fix to lowercase generic keywords</summary>

```diff
-  --serif: ui-serif, Georgia, "Times New Roman", serif;
-  --sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
-  --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
+  --serif: ui-serif, georgia, "Times New Roman", serif;
+  --sans: system-ui, -apple-system, "Segoe UI", roboto, sans-serif;
+  --mono: ui-monospace, "SF Mono", menlo, consolas, monospace;
```
</details>

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@docs/workflows/_assets/workflow.css` around lines 29 - 31, The CSS custom
properties --serif, --sans, and --mono contain capitalized font keywords causing
stylelint value-keyword-case failures; update the font family tokens (e.g.,
"Georgia", "Roboto", "Menlo", "Consolas") to lower-case ("georgia", "roboto",
"menlo", "consolas") in the definitions of --serif, --sans, and --mono so the
values conform to stylelint's lowercase keyword rule.
```

</details>

</blockquote></details>
<details>
<summary>scripts/build_workflow_html.py (1)</summary><blockquote>

`110-115`: _⚠️ Potential issue_ | _🟠 Major_ | _⚡ Quick win_

**Handle non-mapping YAML frontmatter to prevent `AttributeError`.**

`yaml.safe_load(raw)` can return a list, string, or number when the frontmatter isn't a mapping. The `or {}` only handles `None`/falsy values. Later calls to `meta.get(...)` (lines 352, 366) will crash with `AttributeError` if `meta` is a list.




<details>
<summary>Proposed fix</summary>

```diff
     raw = text[4:end]
     try:
-        meta = yaml.safe_load(raw) or {}
+        loaded = yaml.safe_load(raw)
+        meta = loaded if isinstance(loaded, dict) else {}
     except yaml.YAMLError:
         meta = {}
     return meta, text[end + 5 :]
```
</details>

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@scripts/build_workflow_html.py` around lines 110 - 115, yaml.safe_load(raw)
can return non-mapping types which later cause AttributeError when calling
meta.get in this file (see uses at lines referenced around meta.get). After
loading in the block in scripts/build_workflow_html.py (the code that assigns
meta from yaml.safe_load in the extraction function), ensure the loaded value is
a dict: call yaml.safe_load(raw), then if the result is not a mapping (not
isinstance(result, dict)) set meta = {} (and keep the existing except
yaml.YAMLError fallback). Update the assignment around the meta variable in that
extraction function so meta is always a dict before returning.
```

</details>

</blockquote></details>

</blockquote></details>

<details>
<summary>🧹 Nitpick comments (3)</summary><blockquote>

<details>
<summary>scripts/build_workflow_html.py (2)</summary><blockquote>

`251-266`: _⚡ Quick win_

**Add timeout to subprocess call to prevent indefinite hangs.**

The `subprocess.check_output` call to `git log` has no timeout. If git hangs (e.g., slow network filesystem, corrupted index), the script blocks indefinitely. Consider adding a reasonable timeout.



<details>
<summary>Proposed fix</summary>

```diff
     try:
         out = subprocess.check_output(
             [
                 "git",
                 "log",
                 f"-{limit}",
                 "--follow",
                 "--pretty=format:%h|%H|%aI|%s",
                 "--",
                 str(rel),
             ],
             cwd=str(REPO_ROOT),
             stderr=subprocess.DEVNULL,
+            timeout=30,
-        ).decode("utf-8")
-    except subprocess.CalledProcessError:
+        ).decode("utf-8")
+    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
         return []
```
</details>

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@scripts/build_workflow_html.py` around lines 251 - 266, The
subprocess.check_output call that runs the git log (invoked in the block
producing variable out using subprocess.check_output with arguments including
rel, limit and cwd=REPO_ROOT) has no timeout and can hang indefinitely; add a
timeout argument (e.g., timeout=some_seconds) to the subprocess.check_output
call and extend the exception handling to catch subprocess.TimeoutExpired
(alongside subprocess.CalledProcessError) and return [] in that case so the
function fails fast instead of blocking indefinitely.
```

</details>

---

`378-408`: _💤 Low value_

**Consider extracting shared H1-stripping logic.**

The H1-stripping pattern (lines 390-393) duplicates the logic in `render_workflow_page` (lines 354-357). A small helper could reduce duplication:

```python
def strip_leading_h1(body_md: str, default_title: str) -> tuple[str, str]:
    """Return (title, body_without_h1)."""
    lines = body_md.split("\n")
    if lines and lines[0].startswith("# "):
        return lines[0][2:].strip(), "\n".join(lines[1:]).lstrip("\n")
    return default_title, body_md
```

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@scripts/build_workflow_html.py` around lines 378 - 408, Extract the
duplicated H1-stripping logic from render_workflows_home and
render_workflow_page into a small helper function (e.g.
strip_leading_h1(body_md: str, default_title: str) -> tuple[str, str]) that
returns (title, body_without_h1); replace the inline splitting/startswith code
in both render_workflows_home and render_workflow_page with a call to
strip_leading_h1 and use the returned title and body_md values, ensuring the
helper preserves the same behavior (strip the leading "# " line and lstrip the
following newline) and update any type hints/imports as needed.
```

</details>

</blockquote></details>
<details>
<summary>docs/workflows/_assets/workflow.css (1)</summary><blockquote>

`19-25`: _💤 Low value_

**Duplicate color values in design tokens.**

Several gray scale variables share identical hex values:
- `--gray-50` and `--gray-150` both equal `#F0EEE6`
- `--gray-200` and `--gray-300` both equal `#D1CFC5`
- `--gray-700` and `--gray-800` both equal `#3D3D3A`

If intentional (semantic aliases), consider adding a comment clarifying the pattern. Otherwise, deduplicate to reduce confusion.

<details>
<summary>🤖 Prompt for AI Agents</summary>

```
Verify each finding against current code. Fix only still-valid issues, skip the
rest with a brief reason, keep changes minimal, and validate.

In `@docs/workflows/_assets/workflow.css` around lines 19 - 25, The CSS design
token file defines duplicate gray variables which is confusing: --gray-50 and
--gray-150 both use `#F0EEE6`, --gray-200 and --gray-300 both use `#D1CFC5`, and
--gray-700 and --gray-800 both use `#3D3D3A`; either consolidate duplicates
(remove the redundant variables and update any references to use the canonical
names) or, if they are intentional semantic aliases, add a clarifying comment
above the token block explaining the aliasing pattern and keep only one
source-of-truth per color (update usages of --gray-150, --gray-300, --gray-800
to the chosen canonical names like --gray-50, --gray-200, --gray-700
respectively or vice versa).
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
In @.github/workflows/build-workflow-html.yml:
- Around line 13-21: The workflow's triggers (push and pull_request under the
paths key) currently list only docs/workflows, scripts/build_workflow_html.py
and scripts/templates; update the build-workflow-html.yml triggers to also
include this workflow file itself and the pinned docs dependency file so edits
to either re-run CI—specifically add entries for the workflow filename and
install/requirements/requirements-docs.txt to both push.paths and
pull_request.paths in build-workflow-html.yml.

In `@CONTRIBUTING-WORKFLOWS.md`:
- Around line 55-57: Update the two occurrences that state "Leave feedback —
opens a pre-filled GitHub Discussion (`workflow-feedback` category)" (and the
similar phrasing at the later occurrence) to avoid implying the category always
exists; change the copy to a conditional phrase such as "If available, 'Leave
feedback' opens a pre-filled GitHub Discussion (workflow-feedback category)" or
"When provisioned..." so users aren't sent to a dead-end when the category
hasn't been created yet, and apply the same wording change to the second
instance referenced in the diff.

In `@docs/workflows/_assets/training.js`:
- Around line 262-280: buildMarkdown currently filters rows using the raw
state[r.slug], which loses recipes when saved column keys changed; update
buildMarkdown to reuse the same column-normalization logic used by render: for
each recipe compute the normalized key (e.g., call the existing normalize/lookup
helper used in render or add a small helper like normalizeColumn(state[r.slug])
that maps unknown/stale values to "not-started") and use that normalized value
in the filter against COLUMNS keys so renamed columns don’t drop entries;
reference buildMarkdown, COLUMNS, recipes and state[r.slug] when making the
change.
- Around line 36-40: The modality tag is not slugified so multi-word values
produce multiple CSS tokens; update the recipes mapping that sets tag (the const
recipes = (window.BFS2_RECIPES || []).map((r) => ({ ... })) block) to compute
tag by slugifying r.modality (lowercase, replace non-alphanumeric characters and
whitespace with single hyphens, collapse multiple hyphens, trim leading/trailing
hyphens) instead of using r.modality.replace(/^r-/, ""), and ensure any use of
r.tag (e.g., where className = "tag tag-" + r.tag is built) relies on this
slugified value so the generated CSS class is a single stable token.

In `@docs/workflows/direct-cli.md`:
- Around line 166-168: The smoke-test line using `test -s
"$PROJECT/features"/*.parquet` fails when the glob expands to multiple files;
replace it with a robust glob-existence check that handles zero, one, or many
matches (for example, expand the glob into an array and check the array length
or use a glob-aware conditional) so the test succeeds when any .parquet files
exist and fails when none do; locate the `Smoke test` block and the `test -s
"$PROJECT/features"/*.parquet` command and update it accordingly.

In `@docs/workflows/training/40x-spinning-disk-seg-track.html`:
- Around line 20-30: The page contains two top-level headings
("40x-spinning-disk-seg-track" H1 and the body heading "40x 3D spinning-disk
confocal — segmentation and tracking") so update the shared training page
generator/template to emit only one H1: either promote the body heading ("40x 3D
spinning-disk confocal — segmentation and tracking") to the canonical H1 and
replace the preamble title ("40x-spinning-disk-seg-track") with a non-H1
element, or detect an existing H1 and automatically downgrade any subsequent
body-level <h1> to <h2>; implement the change in the template logic that
assembles the preamble and body so only a single top-level <h1> is rendered for
training pages.

In `@docs/workflows/training/board.html`:
- Around line 150-153: The textarea with id "modal-notes" is missing an
accessible label; add a programmatic label by either adding a visible <label>
element associated via for="modal-notes" or by adding an
aria-label/aria-labelledby attribute (e.g., aria-label="Completion notes" or
aria-labelledby referencing an existing element such as the paragraph with id
"modal-body" or a new hidden label). Update the markup around the modal (look
for elements with ids "modal-notes", "modal-body", and "modal-slug") so screen
readers announce the purpose of the field and ensure the label text clearly
describes that these are notes for the trainer.

In `@docs/workflows/training/mitotic-classification.html`:
- Around line 21-31: The page contains two top-level headings: the standalone
<h1>mitotic-classification</h1> wrapper and the markdown-rendered <h1
id="cell-mitotic-classification">Cell mitotic classification</h1>, which creates
duplicate level-1 headings; remove or demote one of them (for example delete the
wrapper <h1>mitotic-classification</h1> or change it to an <h2> or descriptive
lead paragraph) so only a single H1 remains (refer to the headings with text
"mitotic-classification" and id "cell-mitotic-classification").

In `@docs/workflows/training/seg-cell-sorting-plugin.html`:
- Around line 21-31: The document currently uses two top-level headings: the
page title "seg-cell-sorting-plugin" is an <h1> and the section "3D segmentation
and cell sorting plugin" is also an <h1>; change the latter to an <h2> so there
is only a single page-level <h1>. Locate the second heading string "3D
segmentation and cell sorting plugin" (currently wrapped in <h1
id="3d-segmentation-and-cell-sorting-plugin">) and replace its tag with <h2>
(preserve the id and inner text).

In `@scripts/templates/training_index.html.j2`:
- Around line 67-69: Replace the unsafe inline JSON injection using "{{
recipes_json | safe }}" by emitting the raw JSON into a separate <script
type="application/json" id="bfs2-recipes-data"> via Jinja's tojson filter (e.g.
{{ recipes_json | tojson }}) and then, in a normal <script> block, read and
parse that JSON into window.BFS2_RECIPES using
JSON.parse(document.getElementById('bfs2-recipes-data').textContent); update the
template around the recipes_json assignment and the window.BFS2_RECIPES usage to
use this two-step approach (references: recipes_json, window.BFS2_RECIPES).

In `@scripts/templates/workflow.html.j2`:
- Around line 72-73: The label and range input lack an explicit association and
accessible value announcements; add a unique id to the <input type="range"
name="rating"> (e.g., id="rating"), set the <label> to for="rating", and expose
the current value via aria-valuetext on the range. Also add a visible value
element (a <span>) with aria-live="polite" to announce updates and update both
the span text and the input's aria-valuetext whenever the slider changes (attach
an input/change handler that keeps the displayed value and aria-valuetext in
sync).

---

Duplicate comments:
In `@docs/workflows/_assets/workflow.css`:
- Around line 5-8: The stylesheet header comment includes a machine-local path
(/root/.claude/plans/i-need-to-have-drifting-waffle.md) which is
environment-specific; remove that absolute path from the comment in
docs/workflows/_assets/workflow.css (the header comment block at the top of the
file) and either delete the line or replace it with a repository-relative or
generic reference (for example "see design notes" or a relative docs path) so
the header contains only meaningful, non-machine-specific information.
- Around line 29-31: The CSS custom properties --serif, --sans, and --mono
contain capitalized font keywords causing stylelint value-keyword-case failures;
update the font family tokens (e.g., "Georgia", "Roboto", "Menlo", "Consolas")
to lower-case ("georgia", "roboto", "menlo", "consolas") in the definitions of
--serif, --sans, and --mono so the values conform to stylelint's lowercase
keyword rule.

In `@docs/workflows/single-file-pipeline.html`:
- Around line 215-266: The Discussions-based feedback UI is still active though
the workflow-feedback discussion category doesn't exist; disable it by removing
or hiding the "Leave feedback" anchor (the <a> whose href contains
"discussions/new?category=workflow-feedback") and short-circuit the suggest-form
submit handler (element id "suggest-form") so it no longer opens GitHub
Discussions: update the form submit listener to either disable the button and
show a notice or change the URL params to point to a supported path (e.g.,
issues/new) — modify the code that builds params (the variable params and

---

_AllenCell PR body truncated at ~65 KiB (personal PR had 303009 chars of metadata + comments). See the Source PR link above for the full conversation._