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
    └── seg-cell-sorting-plugin.md / .html
```

---

## How the build works

`scripts/build_workflow_html.py` reads each Markdown source, strips MkDocs-only constructs (`=== "Tab"` becomes `<details>`), renders the body with [python-markdown](https://python-markdown.github.io/), and wraps the output in a Jinja template that adds:

- A breadcrumb back to the workflows index.
- A version pill (sourced from `.release-please-manifest.json`).
- An auto-generated **Changelog** section pulled from `git log --follow` for that file.
- A **Living document** footer with three buttons:
  - **Suggest an edit** — opens GitHub's web editor against the source MD.
  - **Leave feedback** — opens a pre-filled GitHub Discussion in the `workflow-feedback` category. _(Hidden in the rendered HTML until the repo enables Discussions with that category — see `DISCUSSIONS_ENABLED` in `scripts/build_workflow_html.py`.)_
  - **Report a problem** — opens a pre-filled Issue with the `docs:workflows` label.
- A per-page **Suggest improvements** widget (lightweight rating + text box that posts to the same Discussion category).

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

## Adding a new training recipe

If your imaging modality isn't covered by the six bundled recipes, add a new one by following the existing pattern:

1. Create `docs/workflows/training/<slug>.md` with YAML frontmatter (`modality`, `magnification`, `dimensions`, `channels`, `sample_type`, `expected_runtime`, `gpu_required`, `outcome`).
2. Use the section structure of an existing recipe: outcome statement → sample expectations → starter configuration → GUI walkthrough → CLI alternative → verification checklist → common pitfalls → next steps.
3. Add a starter CSV at `docs/workflows/training/configs/<slug>.csv`.
4. Register the recipe in `scripts/build_workflow_html.py` `TRAINING_RECIPES` (slug, title, modality label, stage class, rationale).
5. Pick a `stage_class` that matches the visual tone of your recipe (`r-confocal` / `r-mitotic` / `r-labelfree` / `r-lls` / `r-fixed` / `r-plugin` are reusable).
6. Add a nav entry under `Workflows → Training Recipes` in `mkdocs.yml`.
7. Run the build script; commit both the MD and the regenerated HTML.

---

## Versioned releases

Two GitHub Actions workflows publish documentation:

- **`docs.yml`** triggers on every push to `main` and runs `mike deploy --push --update-aliases dev latest`. The `dev` and `latest` aliases on the GitHub Pages site always reflect the tip of `main`.
- **`release-please.yml`** triggers when release-please cuts a release. The `build-versioned-docs` job runs `mike deploy --push --update-aliases <tag> latest`, producing a frozen `<tag>` snapshot plus updating `latest` to point at it.

The MkDocs site at <https://allencell.github.io/biofile-segmentation/> shows a version selector dropdown in the page header. Readers can switch between the live `latest`, the bleeding-edge `dev`, or any tagged release.

The committed `docs/workflows/*.html` files always reflect `main` — the **Suggest an edit** link in the feedback footer always points at the `main` branch so users edit the live version.

---

## Feedback channels

- **Issues** are the always-on feedback path: <https://github.com/AllenCell/biofile-segmentation/issues> with the `docs:workflows` label. The **Report a problem** button on every rendered page opens a pre-filled issue.
- **Discussions** are the long-form alternative *once enabled*. The repo currently keeps Discussions off, so the **Leave feedback** button and the inline suggestion form are hidden in the generated HTML. To turn them on, enable Discussions in repo settings, create a `workflow-feedback` category, then flip `DISCUSSIONS_ENABLED = True` in `scripts/build_workflow_html.py` and regenerate.
- **Issues**: <https://github.com/AllenCell/biofile-segmentation/issues> with the `docs:workflows` label. Use the **Report a problem** button on any HTML page.
- **Pull requests**: direct edits via the **Suggest an edit** button (uses GitHub's web editor) or any normal PR flow against the repository's default branch (`main`).
- **Training completion**: when a user drags a recipe card into `submitted` on the training board (`docs/workflows/training/board.html`), the page opens a pre-filled GitHub Issue tagged `training-completion` with the recipe slug, the user's initials, and any notes. Trainers verify by closing the issue.

---

## Style conventions

- Markdown only for source files; let the build script render the HTML.
- LF line endings (per the project's `.gitattributes`).
- No emojis in committed text unless the user explicitly requests them.
- Code blocks tagged with the language (` ```bash `, ` ```python `, ` ```csv `).
- Cross-link with relative paths between MD files (`[gui to batch](../gui-to-batch.md)`).
- Keep paragraphs short; the design system uses 720px max width and breaks long paragraphs awkwardly.
- Match the placeholder paths used in `docs/quickstart.md` (`/path/to/project/...`, `/data/experiment_001.nd2`).
