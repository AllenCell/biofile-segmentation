"""Self-contained offline HTML reports: one file, plotly.js inlined once, prints to PDF.

A report is a list of :class:`ReportSection` objects, each holding typed
blocks (paragraphs, tables, figures, code). :func:`render_document` turns them
into one HTML document that:

- opens offline from disk -- plotly.js is embedded once, in the head, and
  every figure is plain JSON rendered by one loader script;
- escapes every user string (feature names, paths, recommendation text), so a
  column called ``<script>`` stays text;
- sorts any table on a header click (a few lines of vanilla JS);
- prints to PDF from the browser: ``@page`` margins, one section per page,
  figures and tables sized to the page width.

Figures are Plotly figure dicts or ``plotly.graph_objects.Figure`` objects.
Plotly is imported only when a document holds a figure, so building a
text-only report needs nothing beyond the standard library.
"""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import bfs2

#: Above this many points a scatter switches from SVG to WebGL. SVG prints as
#: vectors but slows the browser past ~10k points; WebGL prints as a raster image.
SVG_POINT_LIMIT = 10_000

#: Colour classes a :class:`Badge` or :class:`Callout` can use.
TONES = ("neutral", "good", "info", "warn", "bad")

DEFAULT_FIGURE_HEIGHT = 420

_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
#: The id of the plotly.js ``<script>`` in the head. No section may use it: its TOC link would jump to the script.
_PLOTLYJS_ID = "plotlyjs"


# ---------------------------------------------------------------------------- blocks


@dataclass(frozen=True)
class Badge:
    """A short coloured label in a table cell or key/value list.

    ``sort_key`` orders the badge in a sortable table (grades sort by severity,
    not alphabetically); without it the text is used.
    """

    text: str
    tone: str = "neutral"
    sort_key: float | None = None

    def __post_init__(self) -> None:
        _check_tone(self.tone)


Cell = str | int | float | bool | Badge | None


@dataclass(frozen=True)
class Paragraph:
    text: str


@dataclass(frozen=True)
class Subheading:
    text: str


@dataclass(frozen=True)
class BulletList:
    items: tuple[str, ...]


@dataclass(frozen=True)
class KeyValues:
    items: tuple[tuple[str, Cell], ...]


@dataclass(frozen=True)
class Callout:
    text: str
    tone: str = "info"
    title: str = ""

    def __post_init__(self) -> None:
        _check_tone(self.tone)


@dataclass(frozen=True)
class CodeBlock:
    text: str
    caption: str = ""


@dataclass(frozen=True)
class ReportTable:
    """A table; ``sortable`` tables sort on a header click, numbers numerically."""

    columns: tuple[str, ...]
    rows: tuple[tuple[Cell, ...], ...]
    caption: str = ""
    sortable: bool = True

    def __post_init__(self) -> None:
        for index, row in enumerate(self.rows):
            if len(row) != len(self.columns):
                raise ValueError(
                    f"ReportTable row {index} has {len(row)} cells but there are {len(self.columns)} columns "
                    f"({list(self.columns)}). Give every row one cell per column (None for an empty cell)."
                )


@dataclass(frozen=True)
class Figure:
    """A Plotly figure (dict or ``go.Figure``); ``half`` puts two side by side on a wide screen."""

    figure: Any
    caption: str = ""
    height: int | None = None
    half: bool = False


Block = Paragraph | Subheading | BulletList | KeyValues | Callout | CodeBlock | ReportTable | Figure


@dataclass(frozen=True)
class ReportSection:
    """One numbered section; ``id`` is its anchor in the table of contents."""

    id: str
    title: str
    blocks: tuple[Block, ...] = ()
    lead: str = ""

    def __post_init__(self) -> None:
        if not _ID_RE.match(self.id):
            raise ValueError(
                f"Section id {self.id!r} is not a valid anchor. Use a letter followed by letters, digits, '-' or "
                "'_', e.g. 'summary' or 'per-feature'."
            )
        if self.id == _PLOTLYJS_ID:
            raise ValueError(
                f"Section id {self.id!r} is reserved for the report's plotly.js script, so the table of contents "
                "could not link to the section. Use another id, e.g. 'plots'."
            )


@dataclass
class _RenderState:
    figures: list[tuple[str, str]] = field(default_factory=list)
    # Element ids in use (the section ids, then each figure's): a figure never reuses one.
    taken: set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------- helpers


def _check_tone(tone: str) -> None:
    if tone not in TONES:
        raise ValueError(f"Unknown tone {tone!r}. Use one of: {', '.join(TONES)}.")


def scatter_trace_type(n_points: int, *, limit: int = SVG_POINT_LIMIT) -> Literal["scatter", "scattergl"]:
    """``scatter`` (SVG, prints as vectors) up to ``limit`` points, ``scattergl`` (WebGL) above."""
    return "scatter" if n_points <= limit else "scattergl"


def quantile_box_trace(
    name: str,
    *,
    q1: float,
    median: float,
    q3: float,
    lowerfence: float,
    upperfence: float,
    color: str | None = None,
) -> dict[str, Any]:
    """A Plotly box drawn from precomputed statistics instead of raw values.

    Keeps a report small: five numbers per box instead of every point.
    """
    if not lowerfence <= q1 <= median <= q3 <= upperfence:
        raise ValueError(
            f"Box {name!r} needs lowerfence <= q1 <= median <= q3 <= upperfence, got "
            f"{lowerfence}, {q1}, {median}, {q3}, {upperfence}."
        )
    trace: dict[str, Any] = {
        "type": "box",
        "name": name,
        "x": [name],
        "q1": [q1],
        "median": [median],
        "q3": [q3],
        "lowerfence": [lowerfence],
        "upperfence": [upperfence],
        "showlegend": False,
        "hoverinfo": "y+name",
    }
    if color is not None:
        trace["marker"] = {"color": color}
    return trace


def format_value(value: Any) -> str:
    """Display text of a table value: 3 decimals, large numbers whole, tiny ones in e-notation."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return "n/a"
        magnitude = abs(value)
        if magnitude >= 1000:
            return f"{value:.0f}"
        if magnitude >= 0.001 or value == 0:
            return f"{value:.3f}"
        return f"{value:.2e}"
    return str(value)


def _e(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _cell_sort(value: Cell) -> tuple[str, str]:
    """(data-sort value, data-type) for a table cell."""
    if isinstance(value, Badge):
        if value.sort_key is not None and math.isfinite(value.sort_key):
            return repr(float(value.sort_key)), "num"
        return value.text, "text"
    if value is None or isinstance(value, bool):
        return ("" if value is None else str(int(value))), "num"
    if isinstance(value, (int, float)):
        return (repr(float(value)) if math.isfinite(value) else ""), "num"
    return str(value), "text"


def _cell_html(value: Cell) -> str:
    if isinstance(value, Badge):
        return f'<span class="badge tone-{value.tone}">{_e(value.text)}</span>'
    return _e(format_value(value))


def _figure_spec(figure: Any) -> tuple[str, int | None]:
    """The figure as script-safe JSON, and the height its layout asks for."""
    try:
        import plotly.io as pio
    except ImportError as exc:
        raise ImportError(
            "This report has figures, which need plotly. Install the analytics extra: pip install 'bfs2[analytics]'."
        ) from exc
    text = pio.to_json(figure, validate=True, remove_uids=True)
    layout = json.loads(text).get("layout", {})
    height = layout.get("height")
    # JSON inside a <script> element: '<', '>' and '&' as \u escapes cannot end the element.
    safe = text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return safe, int(height) if isinstance(height, (int, float)) else None


def _plotlyjs_tag(mode: Literal["inline", "cdn"]) -> str:
    try:
        from plotly.offline import get_plotlyjs, get_plotlyjs_version
    except ImportError as exc:
        raise ImportError(
            "This report has figures, which need plotly. Install the analytics extra: pip install 'bfs2[analytics]'."
        ) from exc
    if mode == "cdn":
        return f'<script id="{_PLOTLYJS_ID}" src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script>'
    return f'<script id="{_PLOTLYJS_ID}" type="text/javascript">{get_plotlyjs()}</script>'


# ---------------------------------------------------------------------------- rendering


def _render_table(table: ReportTable) -> str:
    sortable = " sortable" if table.sortable else ""
    # A sortable header is a native button, so a keyboard can focus it and sort with Enter or Space.
    label = '<button type="button" class="sort-button">{}</button>' if table.sortable else "{}"
    head = "".join(f'<th scope="col">{label.format(_e(c))}</th>' for c in table.columns)
    body: list[str] = []
    for row in table.rows:
        cells = []
        for value in row:
            sort_value, kind = _cell_sort(value)
            cells.append(f'<td data-sort="{_e(sort_value)}" data-type="{kind}">{_cell_html(value)}</td>')
        body.append(f"<tr>{''.join(cells)}</tr>")
    caption = f"<caption>{_e(table.caption)}</caption>" if table.caption else ""
    return (
        f'<div class="table-wrap"><table class="report-table{sortable}">{caption}<thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def _render_block(block: Block, state: _RenderState) -> str:
    if isinstance(block, Paragraph):
        return f"<p>{_e(block.text)}</p>"
    if isinstance(block, Subheading):
        return f"<h3>{_e(block.text)}</h3>"
    if isinstance(block, BulletList):
        return "<ul>" + "".join(f"<li>{_e(item)}</li>" for item in block.items) + "</ul>"
    if isinstance(block, KeyValues):
        rows = "".join(f"<dt>{_e(k)}</dt><dd>{_cell_html(v)}</dd>" for k, v in block.items)
        return f'<dl class="kv">{rows}</dl>'
    if isinstance(block, Callout):
        title = f"<strong>{_e(block.title)}</strong> " if block.title else ""
        return f'<div class="callout tone-{block.tone}">{title}{_e(block.text)}</div>'
    if isinstance(block, CodeBlock):
        caption = f'<div class="code-caption">{_e(block.caption)}</div>' if block.caption else ""
        return f'<div class="code">{caption}<pre><code>{_e(block.text)}</code></pre></div>'
    if isinstance(block, ReportTable):
        return _render_table(block)
    if isinstance(block, Figure):
        spec, layout_height = _figure_spec(block.figure)
        number = len(state.figures) + 1
        while f"figure-{number}" in state.taken:
            number += 1
        target = f"figure-{number}"
        state.taken.add(target)
        state.figures.append((target, spec))
        height = block.height or layout_height or DEFAULT_FIGURE_HEIGHT
        caption = f"<figcaption>{_e(block.caption)}</figcaption>" if block.caption else ""
        half = " half" if block.half else ""
        return (
            f'<figure class="plot-figure{half}"><div class="plot" id="{target}" style="height:{height}px"></div>'
            f"{caption}</figure>"
        )
    raise TypeError(f"Unsupported report block {type(block).__name__}; use one of the block types in report_html.")


def _flatten(value: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Dotted key -> text rows for a nested provenance mapping."""
    if isinstance(value, Mapping):
        if not value:
            return [(prefix, "")] if prefix else []
        rows: list[tuple[str, str]] = []
        for key, item in value.items():
            rows.extend(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return rows
    if isinstance(value, (list, tuple)):
        if all(not isinstance(v, (Mapping, list, tuple)) for v in value):
            return [(prefix, ", ".join(format_value(v) for v in value))]
        rows = []
        for index, item in enumerate(value):
            rows.extend(_flatten(item, f"{prefix}[{index}]"))
        return rows
    return [(prefix, format_value(value))]


def provenance_section(provenance: Mapping[str, Any], *, section_id: str = "provenance") -> ReportSection:
    """A section listing every provenance entry, nested keys flattened to ``a.b[0].c``."""
    rows = tuple((key, text) for key, text in _flatten(provenance))
    return ReportSection(
        id=section_id,
        title="Provenance",
        lead="What produced this report and from which inputs.",
        blocks=(ReportTable(("Entry", "Value"), rows, sortable=False),),
    )


def render_document(
    title: str,
    sections: Sequence[ReportSection],
    *,
    subtitle: str = "",
    provenance: Mapping[str, Any] | None = None,
    plotlyjs: Literal["inline", "cdn"] = "inline",
    generated_at: str | None = None,
) -> str:
    """One self-contained HTML document: header, table of contents, numbered sections.

    Args:
        title: Document title (``<title>`` and the page heading).
        sections: Sections in order; ids must be unique.
        subtitle: One line under the title.
        provenance: Appended as a final "Provenance" section (nested keys flattened).
        plotlyjs: ``inline`` embeds plotly.js once so the file opens offline;
            ``cdn`` links the installed version's CDN copy (smaller, needs a network).
            Ignored when no section holds a figure.
        generated_at: Timestamp shown in the header; default now.

    Raises:
        ValueError: duplicate section ids.
        ImportError: a figure is present and plotly is not installed.
    """
    ordered = list(sections)
    if provenance is not None:
        ordered.append(provenance_section(provenance))
    ids = [s.id for s in ordered]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Section ids must be unique; repeated: {duplicates}. Give each section its own id.")

    state = _RenderState(taken=set(ids))
    toc: list[str] = []
    body: list[str] = []
    for number, section in enumerate(ordered, 1):
        toc.append(f'<li><a href="#{section.id}">{_e(section.title)}</a></li>')
        lead = f'<p class="lead">{_e(section.lead)}</p>' if section.lead else ""
        blocks = "\n".join(_render_block(block, state) for block in section.blocks)
        body.append(
            f'<section class="report-section" id="{section.id}"><h2><span class="num">{number}.</span> '
            f'{_e(section.title)}</h2>{lead}<div class="blocks">\n{blocks}\n</div></section>'
        )

    head_script = _plotlyjs_tag(plotlyjs) if state.figures else ""
    specs = "\n".join(
        f'<script type="application/json" class="plot-spec" data-target="{target}">{spec}</script>'
        for target, spec in state.figures
    )
    stamp = generated_at or datetime.now().isoformat(timespec="seconds")
    subtitle_html = f'<p class="subtitle">{_e(subtitle)}</p>' if subtitle else ""
    version = bfs2.__version__
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="BFS2 {_e(version)}">
<title>{_e(title)}</title>
<style>{_CSS}</style>
{head_script}
</head>
<body>
<header class="report-header"><h1>{_e(title)}</h1>{subtitle_html}<p class="generated">Generated {_e(stamp)} by BFS2 {_e(version)}</p></header>
<nav class="toc" aria-label="Contents"><h2>Contents</h2><ol>{"".join(toc)}</ol></nav>
<main>
{chr(10).join(body)}
</main>
{specs}
<script>{_JS}</script>
</body>
</html>
"""


def write_document(path: str | Path, document: str) -> Path:
    """Write ``document`` as UTF-8 with LF line endings (never the platform default)."""
    target = Path(path)
    target.write_text(document, encoding="utf-8", newline="\n")
    return target


_CSS = """
:root { --fg:#1f2328; --muted:#59636e; --line:#d1d9e0; --bg:#ffffff; --panel:#f6f8fa; --accent:#0969da;
  --good:#1a7f37; --good-bg:#dafbe1; --info:#0969da; --info-bg:#ddf4ff; --warn:#9a6700; --warn-bg:#fff8c5;
  --bad:#cf222e; --bad-bg:#ffebe9; color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg); font: 14px/1.5 system-ui, -apple-system, "Segoe UI",
  Roboto, sans-serif; }
.report-header, nav.toc, main { max-width: 1200px; margin: 0 auto; padding: 0 16px; }
.report-header { padding-top: 24px; }
h1 { font-size: 26px; margin: 0 0 4px; }
.subtitle { margin: 0; font-size: 16px; color: var(--muted); }
.generated { margin: 4px 0 0; color: var(--muted); font-size: 12px; }
nav.toc { margin-top: 16px; }
nav.toc h2 { font-size: 15px; margin: 0 0 4px; }
nav.toc ol { margin: 0; padding-left: 22px; columns: 2 240px; }
.report-section { border-top: 1px solid var(--line); margin-top: 28px; padding-top: 8px; }
.report-section h2 { font-size: 20px; margin: 8px 0; }
.report-section h2 .num { color: var(--muted); }
h3 { font-size: 15px; margin: 16px 0 4px; width: 100%; }
.lead { color: var(--muted); margin-top: 0; }
.blocks { display: flex; flex-wrap: wrap; gap: 8px 16px; }
.blocks > * { flex: 1 1 100%; min-width: 0; }
.blocks > .half { flex: 1 1 calc(50% - 16px); min-width: 300px; }
p { margin: 4px 0; }
.table-wrap { overflow-x: auto; max-width: 100%; }
table.report-table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
table.report-table caption { text-align: left; color: var(--muted); padding: 4px 0; caption-side: top; }
table.report-table th, table.report-table td { border-bottom: 1px solid var(--line); padding: 4px 8px;
  text-align: left; vertical-align: top; }
table.report-table td[data-type="num"] { text-align: right; font-variant-numeric: tabular-nums; }
table.report-table thead th { background: var(--panel); position: sticky; top: 0; }
table.sortable thead th button.sort-button { font: inherit; color: inherit; background: none; border: 0;
  padding: 0; margin: 0; text-align: inherit; cursor: pointer; user-select: none; }
table.sortable thead th button.sort-button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
table.sortable thead th[aria-sort="ascending"]::after { content: " \\25B2"; font-size: 10px; }
table.sortable thead th[aria-sort="descending"]::after { content: " \\25BC"; font-size: 10px; }
table.report-table tbody tr:nth-child(even) { background: #fbfcfd; }
dl.kv { display: grid; grid-template-columns: max-content 1fr; gap: 2px 16px; margin: 4px 0; }
dl.kv dt { color: var(--muted); }
dl.kv dd { margin: 0; overflow-wrap: anywhere; }
.badge { display: inline-block; padding: 0 8px; border-radius: 10px; font-size: 12px; font-weight: 600;
  white-space: nowrap; }
.tone-neutral.badge { background: var(--panel); color: var(--muted); border: 1px solid var(--line); }
.tone-good.badge { background: var(--good-bg); color: var(--good); }
.tone-info.badge { background: var(--info-bg); color: var(--info); }
.tone-warn.badge { background: var(--warn-bg); color: var(--warn); }
.tone-bad.badge { background: var(--bad-bg); color: var(--bad); }
.callout { border-left: 4px solid var(--line); background: var(--panel); padding: 8px 12px; margin: 4px 0; }
.callout.tone-good { border-color: var(--good); background: var(--good-bg); }
.callout.tone-info { border-color: var(--info); background: var(--info-bg); }
.callout.tone-warn { border-color: var(--warn); background: var(--warn-bg); }
.callout.tone-bad { border-color: var(--bad); background: var(--bad-bg); }
.code pre { background: var(--panel); border: 1px solid var(--line); padding: 8px; margin: 2px 0;
  white-space: pre-wrap; overflow-wrap: anywhere; font-size: 12px; }
.code-caption { color: var(--muted); font-size: 12px; }
figure.plot-figure { margin: 4px 0; }
figure.plot-figure .plot { width: 100%; max-width: 100%; }
figcaption { color: var(--muted); font-size: 12px; }
.plot-error { color: var(--bad); padding: 8px; }
@page { size: A4; margin: 14mm; }
@media print {
  body { font-size: 11px; }
  .report-section { break-before: page; border-top: none; }
  .report-section:first-of-type { break-before: auto; }
  figure.plot-figure, table.report-table tr, .callout, .code { break-inside: avoid; }
  table.report-table thead th { position: static; }
  .blocks > .half { flex-basis: 100%; }
  a { color: inherit; text-decoration: none; }
}
"""

_JS = """
(function () {
  function cellValue(row, index) {
    var cell = row.children[index];
    return cell ? [cell.getAttribute('data-sort') || '', cell.getAttribute('data-type')] : ['', 'text'];
  }
  document.querySelectorAll('table.sortable').forEach(function (table) {
    table.querySelectorAll('thead th').forEach(function (th, index) {
      var button = th.querySelector('button.sort-button');
      if (!button) { return; }
      button.addEventListener('click', function () {
        var ascending = th.getAttribute('aria-sort') !== 'ascending';
        table.querySelectorAll('thead th').forEach(function (other) { other.removeAttribute('aria-sort'); });
        th.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
        var body = table.tBodies[0];
        var rows = Array.prototype.slice.call(body.rows);
        rows.sort(function (a, b) {
          var x = cellValue(a, index), y = cellValue(b, index);
          if (x[0] === '' || y[0] === '') { return (x[0] === '') - (y[0] === ''); }
          var cmp = (x[1] === 'num' && y[1] === 'num') ? parseFloat(x[0]) - parseFloat(y[0])
            : x[0].localeCompare(y[0], undefined, {numeric: true});
          return ascending ? cmp : -cmp;
        });
        rows.forEach(function (row) { body.appendChild(row); });
      });
    });
  });
  document.querySelectorAll('script.plot-spec').forEach(function (el) {
    var target = document.getElementById(el.getAttribute('data-target'));
    if (typeof Plotly === 'undefined') {
      target.innerHTML = '<div class="plot-error">Plotly could not be loaded, so this figure cannot be drawn.</div>';
      return;
    }
    var spec = JSON.parse(el.textContent);
    var config = Object.assign({responsive: true, displaylogo: false}, spec.config || {});
    Plotly.newPlot(target, spec.data || [], spec.layout || {}, config);
  });
  window.addEventListener('beforeprint', function () {
    if (typeof Plotly === 'undefined') { return; }
    document.querySelectorAll('.js-plotly-plot').forEach(function (plot) { Plotly.Plots.resize(plot); });
  });
})();
"""


__all__ = [
    "DEFAULT_FIGURE_HEIGHT",
    "SVG_POINT_LIMIT",
    "TONES",
    "Badge",
    "Block",
    "BulletList",
    "Callout",
    "Cell",
    "CodeBlock",
    "Figure",
    "KeyValues",
    "Paragraph",
    "ReportSection",
    "ReportTable",
    "Subheading",
    "format_value",
    "provenance_section",
    "quantile_box_trace",
    "render_document",
    "scatter_trace_type",
    "write_document",
]
