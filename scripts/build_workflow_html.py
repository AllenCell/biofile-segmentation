#!/usr/bin/env python3
"""Render every docs/workflows/**/*.md to a sibling .html using the locked
design system from docs/workflows/_assets/workflow.css.

Run: python scripts/build_workflow_html.py
CI calls this in --check mode (`python scripts/build_workflow_html.py --check`)
on pull requests; commits to main regenerate the HTML automatically.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import markdown
import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = REPO_ROOT / "docs" / "workflows"
TRAINING_DIR = WORKFLOWS_DIR / "training"
DOCS_DIR = REPO_ROOT / "docs"
TEMPLATES_DIR = REPO_ROOT / "scripts" / "templates"
MANIFEST_PATH = REPO_ROOT / ".release-please-manifest.json"

# Base URL of the published GitHub Pages site. Used to construct the
# permalink stored in the audit trail of every workflow-feedback issue.
PAGES_BASE_URL = "https://allencell.github.io/biofile-segmentation/latest/workflows"

# Set to True once the repo enables GitHub Discussions with a
# `workflow-feedback` category. While False, the build omits the
# "Leave feedback" Discussions link and the suggest-improvements form so
# readers aren't sent to a 404. The Issues link stays as the always-on
# fallback.
DISCUSSIONS_ENABLED = False

# Files we render with the workflow template.
# Every non-index *.md under docs/workflows/ belongs here. The list is explicit
# rather than a glob so page order is stable, but that means a new workflow doc
# is silently skipped until it is added -- `analytics` sat unrendered for exactly
# that reason while mkdocs listed it under Workflows and the module docstring
# above promised to render every file.
GENERIC_PAGES = [
    "gui-to-batch",
    "single-file-pipeline",
    "individual-stages-resume",
    "direct-cli",
    "python-api-and-service",
    "analytics",
]

TRAINING_RECIPES = [
    {
        "slug": "40x-spinning-disk-seg-track",
        "title": "40x 3D spinning-disk confocal — segmentation and tracking",
        "modality_label": "confocal · 3d+t",
        "stage_class": "r-confocal",
        "rationale": "Live nuclei or membrane tracking on a workhorse spinning-disk acquisition.",
    },
    {
        "slug": "mitotic-classification",
        "title": "Cell mitotic classification",
        "modality_label": "classify · 3d+t",
        "stage_class": "r-mitotic",
        "rationale": "Time-lapse pipeline with the classifier stage tuned for mitosis events.",
    },
    {
        "slug": "zeiss-20x-labelfree-epithelium",
        "title": "Zeiss 20x label-free — segmentation, cell count, axial epithelium thickness",
        "modality_label": "label-free · plugin",
        "stage_class": "r-labelfree",
        "rationale": "Validated nuclei/cell predictions, reviewed filled tissue masks, and axial thickness maps with coverage QC.",
    },
    {
        "slug": "labelfree-finetune-nuclei",
        "title": "Label-free fine-tune — nuclei (ANM)",
        "modality_label": "label-free · train",
        "stage_class": "r-labelfree",
        "rationale": "Fine-tune the Allen nuclei label-free model from your own BFS project; raw-vs-preprocessed z-attenuation experiment.",
    },
    {
        "slug": "labelfree-finetune-cell",
        "title": "Label-free fine-tune — cell / membrane (ACM v2)",
        "modality_label": "label-free · train",
        "stage_class": "r-labelfree",
        "rationale": "Fine-tune the Allen cell label-free model from your own BFS project; raw-vs-preprocessed z-attenuation experiment.",
    },
    {
        "slug": "lls-seg-track",
        "title": "Lattice light sheet — segmentation and tracking",
        "modality_label": "lls · 3d+t",
        "stage_class": "r-lls",
        "rationale": "Reconstructed LLS volumes with verified calibration, reviewed masks, and linked trajectories.",
    },
    {
        "slug": "fixed-cell-immunostain",
        "title": "3D fixed-cell immunostain analysis",
        "modality_label": "fixed · multi-ch",
        "stage_class": "r-fixed",
        "rationale": "Multi-channel intensity features on fixed IF samples — no time, no tracking.",
    },
    {
        "slug": "seg-cell-sorting-plugin",
        "title": "3D segmentation and Cell Sorting Kinetics",
        "modality_label": "plugin · sorting",
        "stage_class": "r-plugin",
        "rationale": "Spatial mixing of two validated classes using matched object identities and consistently calibrated centroids.",
    },
    {
        "slug": "3d-spheroid-thickness-pipeline",
        "title": "3D spheroid thickness pipeline with VAST export",
        "modality_label": "spheroid · plugin",
        "stage_class": "r-plugin",
        "rationale": "Full pipeline ending in spheroid wall-thickness metrics and OME-Zarr export to a VAST network share.",
    },
    {
        "slug": "tune-grid-search",
        "title": "Pipeline tuning — a reproducible segmentation parameter sweep",
        "modality_label": "tuning · segmentation",
        "stage_class": "r-plugin",
        "rationale": "Sweep segmentation settings, inspect actual masks and count-based rankings, and validate the selected candidate on held-out data.",
    },
]


def get_version() -> str:
    """Read the project version from .release-please-manifest.json.
    Falls back to ``dev`` if the file is missing, unreadable, or contains
    invalid JSON — this is a docs build, not a release gate, so a soft
    failure here is preferable to crashing the script."""
    if MANIFEST_PATH.exists():
        try:
            data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return "dev"
        if isinstance(data, dict):
            for key in ("bfs2", "."):
                if key in data:
                    return str(data[key])
            if data:
                return str(next(iter(data.values())))
    return "dev"


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Strip a YAML frontmatter block and return (metadata, body).
    Coerce non-mapping or invalid YAML to an empty dict so callers can
    safely use ``meta.get(...)``."""
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    raw = text[4:end]
    try:
        loaded = yaml.safe_load(raw)
    except yaml.YAMLError:
        loaded = None
    meta = loaded if isinstance(loaded, dict) else {}
    return meta, text[end + 5 :]


_MD_ONLY_BANNER_RE = re.compile(
    r"<!--\s*bfs:md-only-banner-start\s*-->.*?<!--\s*bfs:md-only-banner-end\s*-->\s*",
    re.DOTALL,
)


def strip_md_only_banners(md_text: str) -> str:
    """Strip ``<!-- bfs:md-only-banner-start --> ... <!-- bfs:md-only-banner-end -->``
    blocks before rendering. These banners are useful when readers view the
    Markdown source on GitHub (the comment markers are invisible on
    GitHub-rendered pages) but redundant in the styled HTML output, where
    the reader is already on the rich page."""
    return _MD_ONLY_BANNER_RE.sub("", md_text)


def strip_mkdocs_admonitions(md_text: str) -> str:
    """Convert MkDocs `=== "Tab"` blocks into `<details>` collapsibles
    that survive a plain CommonMark renderer."""
    out_lines: list[str] = []
    i = 0
    lines = md_text.split("\n")
    in_tab = False
    tab_label = ""
    tab_lines: list[str] = []

    def flush_tab() -> None:
        nonlocal in_tab, tab_label, tab_lines
        if not in_tab:
            return
        # `markdown="1"` + the md_in_html extension on the renderer tells
        # python-markdown to recursively process Markdown inside the details
        # block. Without it, the tab body would be passed through as raw HTML
        # and code fences / lists / links inside the tab wouldn't render.
        out_lines.append(f'<details open markdown="1"><summary>{tab_label}</summary>\n')
        # dedent: the tab body is indented by 4 spaces in MkDocs syntax
        dedented = [re.sub(r"^    ", "", ln) for ln in tab_lines]
        out_lines.append("\n".join(dedented).strip())
        out_lines.append("\n</details>\n")
        in_tab = False
        tab_label = ""
        tab_lines = []

    while i < len(lines):
        line = lines[i]
        m = re.match(r'^=== "(.+)"\s*$', line)
        if m:
            flush_tab()
            in_tab = True
            tab_label = m.group(1)
            i += 1
            continue
        if in_tab:
            # tab body lines start with 4 spaces (MkDocs indent), or are blank
            if line.startswith("    ") or line.strip() == "":
                tab_lines.append(line)
                i += 1
                continue
            # not a tab body line — close the tab block
            flush_tab()
        out_lines.append(line)
        i += 1

    flush_tab()
    return "\n".join(out_lines)


_MD_LINK_RE = re.compile(
    # match href="<path>.md" or href="<path>.md#anchor", but skip anything
    # whose URL starts with a scheme like https://, mailto:, etc.
    r'href="(?!https?:|mailto:|#)([^"]+?)\.md(#[^"]*)?"'
)


def rewrite_md_links_to_html(html: str, *, current_md: Path, html_targets: set[Path]) -> str:
    """Rewrite relative ``*.md`` links so they resolve correctly on the
    deployed GitHub Pages site.

    Three cases:

    1. **Workflow sibling** (target has a sibling HTML in this build) →
       rewrite to ``*.html`` so the design-system page links to its peer.
    2. **Cross-doc into the rest of the docs tree** (e.g.
       ``../PLUGINS.md``, ``../cli.md``) → rewrite to a trailing-slash
       mkdocs directory URL (``../PLUGINS/``). mkdocs serves
       ``docs/PLUGINS.md`` as ``PLUGINS/index.html`` with the default
       ``use_directory_urls: true``; the raw ``.md`` extension 404s.
    3. **Outside the docs tree or unresolvable** → leave the link
       untouched so we never silently mangle a working link.

    Special case: ``index.md`` inside ``docs/workflows/`` maps to
    ``home.html`` rather than ``index.html`` (we generate the workflows
    landing page as ``home.html`` to avoid conflicting with mkdocs's
    auto-render of ``index.md`` under ``--strict``)."""

    docs_root = DOCS_DIR.resolve()

    def repl(m):
        path = m.group(1)
        anchor = m.group(2) or ""
        # resolve the link target relative to the source MD file
        try:
            target = (current_md.parent / f"{path}.md").resolve()
        except (OSError, ValueError):
            return m.group(0)
        # special case: workflows/index.md → workflows/home.html
        if target == (WORKFLOWS_DIR / "index.md").resolve():
            new_path = path[:-5] + "home" if path.endswith("index") else path
            home_target = WORKFLOWS_DIR / "home.html"
            if home_target in html_targets:
                return f'href="{new_path}.html{anchor}"'
            return m.group(0)
        # The training catalog also needs a standalone sibling page: mkdocs
        # owns training/index.html, while raw HTML previews use catalog.html.
        if target == (TRAINING_DIR / "index.md").resolve():
            catalog_target = TRAINING_DIR / "catalog.html"
            if catalog_target in html_targets:
                return f'href="{path[:-5]}catalog.html{anchor}"'
        target_html = target.with_suffix(".html")
        if target_html in html_targets:
            return f'href="{path}.html{anchor}"'
        # Cross-doc link into the rest of the docs tree → mkdocs serves it
        # as a directory URL. Without this, ../PLUGINS.md 404s on Pages.
        try:
            target.relative_to(docs_root)
        except ValueError:
            return m.group(0)
        return f'href="{path}/{anchor}"'

    return _MD_LINK_RE.sub(repl, html)


def render_markdown(md_text: str, *, current_md: Path, html_targets: set[Path]) -> str:
    """Render Markdown to HTML with a stable extension set, rewriting MD
    links to their HTML siblings where one exists."""
    md = markdown.Markdown(
        extensions=[
            "tables",
            # pymdownx.superfences supersedes the stdlib fenced_code extension
            # and crucially handles fenced ``` blocks inside list items —
            # which the stdlib version mangles into inline <code> when the
            # block sits inside a numbered list nested under a <details> tab.
            "pymdownx.superfences",
            "def_list",
            "footnotes",
            "toc",
            "sane_lists",
            "attr_list",
            # md_in_html lets us emit <details markdown="1">…raw md…</details>
            # from strip_mkdocs_admonitions and have the body render properly.
            "md_in_html",
        ],
        extension_configs={"toc": {"permalink": False}},
    )
    return rewrite_md_links_to_html(md.convert(md_text), current_md=current_md, html_targets=html_targets)


def git_changelog(file_path: Path, limit: int = 20) -> list[dict]:
    """Return the last `limit` commits touching this file (newest first)."""
    rel = file_path.relative_to(REPO_ROOT)
    try:
        out = subprocess.check_output(
            [
                "git",
                "log",
                f"-{limit}",
                "--follow",
                # Pin the short SHA length so `%h` is stable across
                # environments. Without this, git's `core.abbrev = auto`
                # picks a length based on local repo state (typically 7
                # on small repos, 8+ on larger ones) — the GitHub Actions
                # checkout produced 8-char SHAs while local dev produced
                # 7, so the embedded last-commit hash in the rendered
                # HTML drifted between environments and the CI verify
                # check failed.
                "--abbrev=7",
                "--pretty=format:%h|%H|%aI|%s",
                "--",
                str(rel),
            ],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        ).decode("utf-8")
    except subprocess.CalledProcessError:
        return []
    entries = []
    for line in out.strip().split("\n"):
        if not line:
            continue
        parts = line.split("|", 3)
        if len(parts) != 4:
            continue
        sha, full_sha, iso, subject = parts
        entries.append(
            {
                "sha": sha,
                "full_sha": full_sha,
                "when": iso[:10],
                "subject": subject,
            }
        )
    return entries


def stage_inner_html(recipe: dict) -> str:
    """Return the HTML that goes inside `.stage` for a recipe artboard."""
    cls = recipe["stage_class"]
    if recipe["slug"] == "tune-grid-search":
        # Cross-cutting tuning recipe: reuse the .r-plugin card styling but
        # give it tuning-specific steps (the generic r-plugin copy talks about
        # "channel layout", which doesn't apply to a parameter sweep).
        return f"""<div class="r-plugin">
  <h3>{recipe["title"].split(" — ")[0]}</h3>
  <ol>
    <li>Validate a base config<span>Run <code>bfs tune analyze</code> until the stage is headless-valid.</span></li>
    <li>Grid-search the stage<span>Sweep any <code>seg_nuclei_*</code> param(s) over 2–4 values each.</span></li>
    <li>Rank and write back<span>Score the outputs and save the winning params CSV.</span></li>
  </ol>
</div>"""
    if cls in ("r-confocal", "r-fixed"):
        # simple/typographic stage
        return f"""<div class="{cls}">
  <h3>{recipe["title"].split(" — ")[0]}</h3>
  <p>{recipe["rationale"]}</p>
  <span class="btn">Start recipe</span>
</div>"""
    if cls == "r-labelfree":
        return f"""<div class="r-labelfree">
  <svg width="120" height="90" viewBox="0 0 120 90" aria-hidden="true">
    <rect x="14" y="20" width="72" height="54" rx="8" fill="var(--panel)" stroke="var(--line)" stroke-width="1.5"/>
    <rect x="34" y="10" width="72" height="54" rx="8" fill="var(--oat)"/>
    <line x1="46" y1="26" x2="92" y2="26" stroke="var(--slate)" stroke-width="2" stroke-linecap="round"/>
    <line x1="46" y1="38" x2="80" y2="38" stroke="var(--slate)" stroke-width="2" stroke-linecap="round" opacity="0.5"/>
    <circle cx="98" cy="60" r="12" fill="var(--clay)"/>
    <path d="M98 55 v10 M93 60 h10" stroke="white" stroke-width="2" stroke-linecap="round"/>
  </svg>
  <h3>{recipe["title"].split(" — ")[0]}</h3>
  <p>{recipe["rationale"]}</p>
  <span class="btn">Start recipe</span>
</div>"""
    if cls == "r-lls":
        return f"""<div class="r-lls">
  <div class="float">
    <div class="card"></div>
    <div class="card"></div>
    <div class="card"></div>
  </div>
  <div class="shadow"></div>
  <h3>{recipe["title"].split(" — ")[0]}</h3>
  <p>{recipe["rationale"]}</p>
</div>"""
    if cls in ("r-mitotic", "r-plugin"):
        return f"""<div class="{cls}">
  <h3>{recipe["title"].split(" — ")[0]}</h3>
  <ol>
    <li>Open the recipe<span>Read the outcome statement and channel layout.</span></li>
    <li>Load the starter CSV<span>Drop it into the GUI sidebar to seed every page.</span></li>
    <li>Run on a small ROI<span>Verify the QC outputs before scaling up.</span></li>
  </ol>
</div>"""
    return f"<div><h3>{recipe['title']}</h3></div>"


def render_workflow_page(
    md_path: Path,
    *,
    template,
    version: str,
    include_suggest_widget: bool,
    eyebrow: str,
    assets_root: str,
    html_targets: set[Path],
    md_filename_override: str | None = None,
    html_rel_override: str | None = None,
) -> str:
    """Render a single workflow MD to HTML using `workflow.html.j2`.

    ``html_rel_override`` names the OUTPUT page when it is not the source
    name with a swapped suffix -- the training catalog renders ``index.md``
    to ``catalog.html``. Feedback links must point at the page the reader is
    actually on, and carry that page's slug, or they land on (and are filed
    against) ``training/index.html``, which is a different page.
    """
    raw = md_path.read_text(encoding="utf-8")
    meta, body_md = parse_frontmatter(raw)
    body_md = strip_md_only_banners(body_md)
    body_md = strip_mkdocs_admonitions(body_md)
    # Always strip a leading "# Title" line if one exists so the template's
    # own <h1> doesn't render alongside a body H1. Use the frontmatter title
    # when present, otherwise promote the stripped H1 text.
    # Strip leading whitespace/blank lines first — parse_frontmatter and the
    # banner stripper can leave a leading "\n" that would otherwise put an
    # empty string at body_lines[0] and skip the dedup.
    body_md = body_md.lstrip("\n")
    title = meta.get("title")
    body_lines = body_md.split("\n")
    if body_lines and body_lines[0].startswith("# "):
        if not title:
            title = body_lines[0][2:].strip()
        body_md = "\n".join(body_lines[1:]).lstrip("\n")
    title = title or md_path.stem

    body_html = render_markdown(body_md, current_md=md_path, html_targets=html_targets)
    changelog = git_changelog(md_path)
    md_filename = md_filename_override or md_path.relative_to(WORKFLOWS_DIR).as_posix()
    html_rel = html_rel_override or md_path.relative_to(WORKFLOWS_DIR).with_suffix(".html").as_posix()
    page_url = f"{PAGES_BASE_URL}/{html_rel}"
    last_commit_sha = changelog[0]["sha"] if changelog else ""
    last_commit_full = changelog[0]["full_sha"] if changelog else ""
    return template.render(
        title=title,
        eyebrow=eyebrow,
        outcome=meta.get("outcome"),
        body=body_html,
        aside=None,
        version=version,
        md_filename=md_filename,
        slug=Path(html_rel).stem,
        changelog=changelog,
        include_suggest_widget=include_suggest_widget,
        assets_root=assets_root,
        page_url=page_url,
        last_commit_sha=last_commit_sha,
        last_commit_full=last_commit_full,
    )


def render_workflows_home(env, version: str, html_targets: set[Path]) -> str:
    """Render docs/workflows/index.md as docs/workflows/home.html.

    We use a different filename than ``index.html`` so it doesn't conflict
    with mkdocs's auto-rendered ``index.md`` (mkdocs would emit a warning
    and exclude one of them in --strict mode)."""
    md_path = WORKFLOWS_DIR / "index.md"
    raw = md_path.read_text(encoding="utf-8")
    _, body_md = parse_frontmatter(raw)
    body_md = strip_md_only_banners(body_md)
    body_md = strip_mkdocs_admonitions(body_md)
    body_md = body_md.lstrip("\n")
    title = "Step-by-step Workflows"
    body_lines = body_md.split("\n")
    if body_lines and body_lines[0].startswith("# "):
        title = body_lines[0][2:].strip()
        body_md = "\n".join(body_lines[1:]).lstrip("\n")
    body_html = render_markdown(body_md, current_md=md_path, html_targets=html_targets)
    template = env.get_template("workflow.html.j2")
    changelog = git_changelog(md_path)
    last_commit_sha = changelog[0]["sha"] if changelog else ""
    last_commit_full = changelog[0]["full_sha"] if changelog else ""
    return template.render(
        title=title,
        eyebrow="BFS2 · workflows",
        outcome=None,
        body=body_html,
        aside=None,
        version=version,
        md_filename="index.md",
        slug="index",
        changelog=changelog,
        include_suggest_widget=False,
        assets_root=".",
        page_url=f"{PAGES_BASE_URL}/home.html",
        last_commit_sha=last_commit_sha,
        last_commit_full=last_commit_full,
    )


def render_training_index(env, version: str) -> str:
    recipes = []
    for r in TRAINING_RECIPES:
        recipes.append({**r, "stage_html": stage_inner_html(r)})
    template = env.get_template("training_index.html.j2")
    # Pass the recipe list as a Python value and let Jinja's tojson filter
    # serialize it inside the template. tojson handles HTML-script escaping
    # (e.g. </script>, U+2028/U+2029) which a raw json.dumps + |safe doesn't.
    recipes_data = [
        {
            "slug": r["slug"],
            "title": r["title"],
            "modality": r["stage_class"],
            "runtime": "M",
        }
        for r in TRAINING_RECIPES
    ]
    return template.render(
        recipes=recipes,
        recipes_data=recipes_data,
        version=version,
        assets_root="..",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Render to memory and fail if the on-disk HTML differs (CI mode).",
    )
    args = parser.parse_args()

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html"]),
        keep_trailing_newline=True,
    )
    # Emit UTF-8 literals in tojson output instead of ASCII escapes. Jinja's
    # default policy mirrors json.dumps (ensure_ascii=True) and turns em-dashes
    # into six-char backslash-u escapes inside the recipes-json script island;
    # the file is served as UTF-8 with a UTF-8 meta charset, so literal
    # em-dashes parse identically and survive round-tripping through the
    # GitHub API (which JSON-decodes content payloads on the way in).
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "sort_keys": True}
    # Make the global feature flags available to every template render.
    env.globals["discussions_enabled"] = DISCUSSIONS_ENABLED
    workflow_template = env.get_template("workflow.html.j2")
    version = get_version()

    # Pre-compute the set of HTML output paths so render_workflow_page can
    # only rewrite *.md links whose target has a sibling HTML in this build.
    html_targets: set[Path] = {WORKFLOWS_DIR / f"{slug}.html" for slug in GENERIC_PAGES}
    if TRAINING_DIR.exists():
        for recipe in TRAINING_RECIPES:
            html_targets.add(TRAINING_DIR / f"{recipe['slug']}.html")
        html_targets.add(TRAINING_DIR / "board.html")
        html_targets.add(TRAINING_DIR / "catalog.html")
    # The workflows index renders to home.html (not index.html, which would
    # conflict with mkdocs's auto-render of index.md in --strict mode).
    html_targets.add(WORKFLOWS_DIR / "home.html")

    targets: list[tuple[Path, str]] = []  # (path, html)

    # Generic workflow pages
    for slug in GENERIC_PAGES:
        md_path = WORKFLOWS_DIR / f"{slug}.md"
        if not md_path.exists():
            print(f"warn: missing {md_path}", file=sys.stderr)
            continue
        html = render_workflow_page(
            md_path,
            template=workflow_template,
            version=version,
            include_suggest_widget=True,
            eyebrow="BFS2 · workflows",
            assets_root=".",
            html_targets=html_targets,
        )
        targets.append((WORKFLOWS_DIR / f"{slug}.html", html))

    # Training recipe pages
    if TRAINING_DIR.exists():
        for recipe in TRAINING_RECIPES:
            md_path = TRAINING_DIR / f"{recipe['slug']}.md"
            if not md_path.exists():
                continue
            html = render_workflow_page(
                md_path,
                template=workflow_template,
                version=version,
                include_suggest_widget=True,
                eyebrow=f"BFS2 · training · {recipe['modality_label']}",
                assets_root="..",
                html_targets=html_targets,
                md_filename_override=f"training/{recipe['slug']}.md",
            )
            targets.append((TRAINING_DIR / f"{recipe['slug']}.html", html))

        targets.append(
            (
                TRAINING_DIR / "catalog.html",
                render_workflow_page(
                    TRAINING_DIR / "index.md",
                    template=workflow_template,
                    version=version,
                    include_suggest_widget=True,
                    eyebrow="BFS2 · training examples",
                    assets_root="..",
                    html_targets=html_targets,
                    md_filename_override="training/index.md",
                    html_rel_override="training/catalog.html",
                ),
            )
        )

        # Interactive training board (recipe grid + drag-and-drop triage).
        # Lives at training/board.html so it doesn't collide with the
        # mkdocs-rendered training/index.md.
        targets.append((TRAINING_DIR / "board.html", render_training_index(env, version)))

    # Workflows landing page rendered to home.html (avoids mkdocs collision).
    targets.append((WORKFLOWS_DIR / "home.html", render_workflows_home(env, version, html_targets)))

    # When checking for drift in CI, ignore the auto-generated <section
    # class="changelog">…</section> block. The changelog references the
    # most recent commit touching the MD, which by definition is *this*
    # commit — so it always drifts by one entry until the post-merge
    # auto-commit on main catches up. The body content (everything else)
    # must match.
    #
    # Also elide the <section class="feedback">…</section> block for the
    # same reason: it embeds last_commit_sha / last_commit_full from the
    # per-file changelog into the Suggest-changes URL and the "built from"
    # hint. `git log --follow` can return a different first-touch commit
    # in CI vs locally when the runner checks out the PR's synthetic merge
    # ref (refs/pull/N/merge) instead of the head ref — the static text
    # is unchanged but the embedded SHA strings flip. We want CI to fail
    # on real body drift, not on auto-derived commit-hash differences.
    # The static template text for both sections is reviewed by the template
    # author when workflow.html.j2 itself is edited.
    changelog_re = re.compile(r'<section class="changelog">.*?</section>', re.DOTALL)
    feedback_re = re.compile(r'<section class="feedback">.*?</section>', re.DOTALL)

    def stable_body(s: str) -> str:
        s = changelog_re.sub("<!-- changelog elided for diff -->", s)
        s = feedback_re.sub("<!-- feedback elided for diff -->", s)
        return s

    failed = []
    for out_path, html in targets:
        # Normalize whitespace-only lines left by Jinja control blocks.
        html = re.sub(r"(?m)^[ \t]+$", "", html)
        existing = out_path.read_text(encoding="utf-8") if out_path.exists() else None
        if existing == html:
            print(f"unchanged: {out_path.relative_to(REPO_ROOT)}")
            continue
        if args.check:
            if existing is not None and stable_body(existing) == stable_body(html):
                print(f"commit-sha drift (ignored): {out_path.relative_to(REPO_ROOT)}")
                continue
            failed.append(out_path)
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html, encoding="utf-8")
        print(f"wrote:     {out_path.relative_to(REPO_ROOT)}")

    if failed:
        print("\nERROR: workflow HTML is out of date for:", file=sys.stderr)
        for p in failed:
            print(f"  - {p.relative_to(REPO_ROOT)}", file=sys.stderr)
        print(
            "\nRun `python scripts/build_workflow_html.py` locally and commit the diff.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
