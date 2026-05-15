# Contributing to the BFS2 workflow docs

The workflow docs under `docs/workflows/` are a living document. They evolve with user feedback, ship as both Markdown (this repo) and standalone HTML (auto-generated alongside each MD), and snapshot per release on the GitHub Pages site.

This guide explains how to propose a change, how the dual MD/HTML pipeline works, and where versioned snapshots live.

---

## TL;DR

1. Edit the Markdown file under `docs/workflows/` (or `docs/workflows/training/`).
2. Locally run `python scripts/build_workflow_html.py` to regenerate the sibling HTML.
3. Commit both the `.md` and `.html` changes.
4. Open a pull request. CI runs `--check` and fails if you forgot to regenerate the HTML.

---

## File layout

```text
docs/workflows/
├── index.md                              # generic workflow index (mkdocs)
├── gui-to-batch.md / .html               # pair: source + generated
├── single-file-pipeline.md / .html
├── individual-stages-resume.md / .html
├── direct-cli.md / .html
├── python-api-and-service.md / .html
├── _assets/
│   ├── workflow.css                      # shared design system
│   └── training.js                       # interactive triage board
└── training/
    ├── index.md                          # training landing (mkdocs)
    ├── board.html                        # interactive board (no MD twin)
    ├── configs/
    │   └── *.csv                         # starter processing_parameters
    ├── 40x-spinning-disk-seg-track.md / .html
    ├── mitotic-classification.md / .html
    ├── zeiss-20x-labelfree-epithelium.md / .html
    ├── lls-seg-track.md / .html
    ├── fixed-cell-immunostain.md / .html
    ├── seg-cell-sorting-plugin.md / .html
    └── 3d-spheroid-thickness-pipeline.md / .html
```

---

## How the build works

`scripts/build_workflow_html.py` reads each Markdown source, strips MkDocs-only constructs (`=== "Tab"` becomes `<details>`), renders the body with [python-markdown](https://python-markdown.github.io/), and wraps the output in a Jinja template that adds:

- A breadcrumb back to the workflows index.
- A version pill (sourced from `.release-please-manifest.json`).
- An auto-generated **Changelog** section pulled from `git log --follow` for that file.
- A **Living document** footer with one button — **Suggest changes** — that opens the structured Issue Form at `.github/ISSUE_TEMPLATE/workflow-feedback.yml`. The page URL and the full 40-character commit SHA the page was built from are pre-filled into hidden form fields, so every report ties back to a specific source revision. Underneath the button, a permalink shows the short SHA and links to the full commit on GitHub — readers can confirm which revision they're looking at without opening the form.
- An optional per-page **Suggest improvements** widget (rating + textarea) that posts to a `workflow-feedback` GitHub Discussion. The widget is gated behind `DISCUSSIONS_ENABLED = False` in `scripts/build_workflow_html.py`; when discussions are off, the widget is omitted entirely so readers aren't sent to a 404. The Issue-Form button stays as the always-on feedback path.

Generated HTML is committed alongside the MD so anyone browsing the repo on GitHub can open the HTML directly without running mkdocs.

### Run it locally

```bash
pip install Markdown Jinja2 PyYAML
python scripts/build_workflow_html.py
```

Use `--check` to dry-run and exit non-zero if any HTML drifted (this is what CI runs):

```bash
python scripts/build_workflow_html.py --check
```

`--check` ignores the auto-generated `<section class="changelog">…</section>` block when comparing — that section references the most recent commit touching the source MD, which by definition is the commit you're about to push, so it always lags by one entry until CI on `main` regenerates and commits the catch-up. The body content (everything else) must match.

---

## Proposing a doc change

1. **Edit the MD.** Keep the structure consistent with neighbouring docs — the Jinja template makes assumptions about the first H1 being the title and the body following.
2. **Regenerate.** Run `python scripts/build_workflow_html.py`. It will print `wrote: …` for each file it updated.
3. **Stage both.** Commit the `.md` and the regenerated `.html` together.
4. **Open a PR.** The `Build workflow HTML` CI job runs `--check`; it fails if the HTML is stale, with a message pointing you back at this guide.

---

## Adding a new generic workflow

A "generic" workflow is one of the top-level pipeline docs under `docs/workflows/` (gui-to-batch, single-file-pipeline, etc.). Add one when your audience needs a new entry-point flavour, not just a modality-specific tweak — if the page describes a *way of running BFS2* rather than *a specific imaging setup*, it belongs here.

1. Create `docs/workflows/<slug>.md`. Optional YAML frontmatter (`title`, `outcome`); the build strips a leading `# Title` line so you can write the page naturally.
2. Add `"<slug>"` to `GENERIC_PAGES` in `scripts/build_workflow_html.py`.
3. Add a nav entry under `Workflows` in `mkdocs.yml` — pages are listed individually, not globbed.
4. Add a row to the **Generic pipelines** table in `README.md` linking to both the `.md` and the live Pages URL (`https://allencell.github.io/biofile-segmentation/latest/workflows/<slug>.html`).
5. (Optional) Add a row to the decision matrix in `docs/workflows/index.md` so the workflows landing page surfaces the new flow.
6. Run `python scripts/build_workflow_html.py`. The script writes `docs/workflows/<slug>.html` automatically.
7. Commit both the `.md` and the regenerated `.html`. CI's `--check` job will reject a PR that has the `.md` but stale or missing `.html`.

---

## Adding a new training recipe

Training recipes are modality- or pipeline-specific; they extend the generic workflows with concrete parameters, a starter CSV, and a verification checklist. The bundled recipes live under `docs/workflows/training/`.

1. Create `docs/workflows/training/<slug>.md` with YAML frontmatter covering `modality`, `magnification`, `dimensions`, `channels`, `sample_type`, `expected_runtime`, `gpu_required`, `outcome`.
2. Use the standard 8-section structure: **What this recipe gives you** → **Sample expectations** → **Starter configuration** → **GUI walkthrough** → **CLI alternative** → **Verification checklist** → **Common pitfalls** → **Next steps**. Cross-link with relative paths (`../../plugins/<plugin>.md`, `../gui-to-batch.md`); the build rewrites `.md` links to either `.html` (workflow siblings) or directory URLs (cross-doc into the rest of the docs tree).
3. Add a starter CSV at `docs/workflows/training/configs/<slug>.csv` with the schema `Parameter,Value,Stage,Description`. Use stages `io`, `metadata`, `preprocess`, `segment`, `features`, `classify`, `track`, `plugins`, `postprocess`. Keep the row count tight — only parameters that distinguish this recipe from defaults.
4. Register the recipe in `scripts/build_workflow_html.py` `TRAINING_RECIPES`. Required dict fields:
   - `slug` — file stem; renders to `<slug>.html`.
   - `title` — full descriptive name.
   - `modality_label` — short tag for the recipe card (e.g. `"spheroid · plugin"`, `"confocal · 3d+t"`).
   - `stage_class` — reuse one of `r-confocal` / `r-mitotic` / `r-labelfree` / `r-lls` / `r-fixed` / `r-plugin`. Each maps to a visual artboard variant in `_assets/workflow.css` and a layout branch in the build script's `stage_inner_html()`. Adding a new class requires both a new CSS block and a new `stage_inner_html` branch — most recipes can reuse an existing class.
   - `rationale` — 1–2 sentence elevator pitch shown on the recipe card.
5. Add a nav entry under `Workflows → Training Recipes` in `mkdocs.yml`.
6. Add a row to the **Modality-specific training recipes** table in `README.md`.
7. Add a row to the **Recipes at a glance** table in `docs/workflows/training/index.md`.
8. Run `python scripts/build_workflow_html.py`. This regenerates both `<slug>.html` and `training/board.html` (the interactive triage board re-reads `TRAINING_RECIPES` on every build, so any new recipe shows up there automatically).
9. (Optional) If your plugin needs a postprocess export to a network share, set `post_network_base` in the starter CSV (or document `--network-base '<UNC>'` in the CLI block). The plugin postprocess pipeline calls `copy_to_network()` in `bfs2/postprocessing/manifest_generator.py`.
10. Commit the `.md`, the `.csv`, the regenerated `.html`, and the regenerated `training/board.html`. Push. CI runs `--check` against the diff.

---

## Versioned releases

Two GitHub Actions workflows publish documentation:

- **`docs.yml`** triggers on every push to `main` and runs `mike deploy --push --update-aliases --alias-type=redirect dev latest`. The `dev` and `latest` aliases on the GitHub Pages site always reflect the tip of `main`.
- **`release-please.yml`** triggers when release-please cuts a release. The `build-versioned-docs` job runs `mike deploy --push --update-aliases --alias-type=redirect <tag> latest`, producing a frozen `<tag>` snapshot plus updating `latest` to point at it.

The `--alias-type=redirect` flag matters: GitHub Pages does not follow filesystem symlinks (mike's default alias style), so `latest/` would 404 without an HTML redirect page. Both `mike deploy` invocations must include the flag.

The MkDocs site at <https://allencell.github.io/biofile-segmentation/> shows a version selector dropdown in the page header. Readers can switch between the live `latest`, the bleeding-edge `dev`, or any tagged release. The Pages site is publicly viewable on GitHub Pro even though the source repo is private — readers don't need a GitHub account or repo access to read the docs.

The committed `docs/workflows/*.html` files always reflect `main` — the **Suggest changes** button in the feedback footer points at the `workflow-feedback` Issue Form on the default branch, so feedback always lands against the live version.

---

## Feedback channels

- **Workflow-feedback Issue Form** is the always-on feedback path. Every rendered HTML page has a **Suggest changes** button that opens `.github/ISSUE_TEMPLATE/workflow-feedback.yml` with the page URL and the full source-version commit SHA pre-filled into hidden fields. The form's structured `suggestion` and optional `context` fields keep the report well-shaped without forcing the reader to write Markdown by hand. Issues land with the `docs:workflows` and `workflow-feedback` labels.
- **Discussions** are the long-form alternative *once enabled*. The repo currently keeps Discussions off, so the per-page **Suggest improvements** widget (rating + free-text) is omitted from the generated HTML. To turn it on, enable Discussions in repo settings, create a `workflow-feedback` category, then flip `DISCUSSIONS_ENABLED = True` in `scripts/build_workflow_html.py` and regenerate.
- **Pull requests**: any normal PR flow against the repository's default branch (`main`) is welcome. There is no in-page "Edit on GitHub" button — readers file the Issue Form, maintainers triage and edit.
- **Training completion**: when a user drags a recipe card into `submitted` on the training board (`docs/workflows/training/board.html`), the page opens a pre-filled GitHub Issue tagged `training-completion` with the recipe slug, the user's initials, and any notes. Trainers verify by closing the issue.

---

## Verification before merge

Before pushing, run:

```bash
python scripts/build_workflow_html.py --check
```

`--check` exits non-zero if any HTML drifted from its source MD. It ignores the auto-generated `<section class="changelog">…</section>` block when comparing — that section references the most recent commit touching the source MD, which by definition is the commit you're about to push, so it always lags by one entry until the post-merge `regenerate` job in `.github/workflows/build-workflow-html.yml` catches up on `main`. The body content (everything else, including the `last_commit_full` SHA embedded in the **Suggest changes** button URL) must match.

If you forgot to commit the regenerated HTML, the PR's `verify` job will fail with a pointer back to this guide. Fix it by running the build locally and committing the `.html` files alongside the `.md`. Don't try to hand-edit the HTML — the next regeneration will overwrite it and the diff will look hostile in review.

---

## Style conventions

- Markdown only for source files; let the build script render the HTML.
- LF line endings (per the project's `.gitattributes`).
- No emojis in committed text unless the user explicitly requests them.
- Code blocks tagged with the language (` ```bash `, ` ```python `, ` ```csv `).
- Cross-link with relative paths between MD files (`[gui to batch](../gui-to-batch.md)`).
- Keep paragraphs short; the design system uses 720px max width and breaks long paragraphs awkwardly.
- Match the placeholder paths used in `docs/quickstart.md` (`/path/to/project/...`, `/data/experiment_001.nd2`).
