"""Whole-view snapshot of the Data Viewer: every panel, the active filters, the KPIs and the view config.

A figure shared without its filter context misleads: a default QC rule once hid
16% of a plate's objects with nothing on screen saying so. A snapshot therefore
records, next to every panel figure, the filters in force (:func:`describe_filter_spec`,
one plain-language line per active clause), the KPI cards and the view config JSON
that restores the layout.

- :func:`build_view_snapshot_html` renders one self-contained HTML file through
  :mod:`bfs2.analytics.report_html` (plotly.js inlined once, so it opens offline
  and prints to PDF from the browser);
- :func:`write_view_snapshot` writes that file, or a zip holding it plus each
  panel's figure JSON, ``filters.txt``, ``kpis.csv``, ``view_config.json`` and a
  ``manifest.json``.

Nothing here imports Dash; plotly is needed only when a panel holds a figure.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

from bfs2.analytics.report_html import (
    BulletList,
    Callout,
    CodeBlock,
    Figure,
    Paragraph,
    ReportSection,
    ReportTable,
    render_document,
    write_document,
)

__all__ = [
    "SNAPSHOT_FORMATS",
    "SnapshotKpi",
    "SnapshotPanel",
    "build_view_snapshot_html",
    "describe_filter_spec",
    "snapshot_figure",
    "write_view_snapshot",
]

SnapshotFormat = Literal["html", "zip"]
SNAPSHOT_FORMATS: tuple[SnapshotFormat, ...] = ("html", "zip")

# The viewer's dark figure background: a figure left transparent (the fit card's)
# would draw light text on the report's white page.
_DARK_PAPER = "#0f1117"
_LIST_PREVIEW = 8
_SIZE_SENTINEL = "__volume__"


@dataclass(frozen=True)
class SnapshotPanel:
    """One panel of the view: a Plotly ``figure`` or a ``table`` (columns, rows), plus a ``note``.

    A panel with neither (a type the snapshot cannot capture) is listed with its note.
    """

    title: str
    kind: str
    figure: Any = None
    table: tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]] | None = None
    note: str = ""


@dataclass(frozen=True)
class SnapshotKpi:
    """One KPI card as shown: label, value text and sub-line."""

    label: str
    value: str
    sub: str = ""


def _num(value: Any) -> str:
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value)


def _listing(values: Sequence[Any], limit: int = _LIST_PREVIEW) -> str:
    items = [str(v) for v in values]
    head = ", ".join(items[:limit])
    return f"{head} (+{len(items) - limit} more)" if len(items) > limit else head


def _label(column: str | None, labels: Mapping[str, str]) -> str:
    if not column:
        return "size"
    if column == _SIZE_SENTINEL:
        return labels.get(column, "size (volume or area)")
    return labels.get(column, column)


def _range_text(lo: Any, hi: Any, *, percentile: bool = False) -> str:
    unit = "th percentile" if percentile else ""
    if lo is None and hi is None:
        return "any value"
    if lo is None:
        return f"≤ {_num(hi)}{unit}"
    if hi is None:
        return f"≥ {_num(lo)}{unit}"
    return f"{_num(lo)}–{_num(hi)}{unit}"


def _direction_text(direction: str, factor: Any) -> str:
    f = _num(factor)
    if direction == "below":
        return f"below the median / {f}"
    if direction == "both":
        return f"above {f}× or below 1/{f}× the median"
    return f"above {f}× the median"


def _qc_lines(spec: Any, labels: Mapping[str, str]) -> list[str]:
    lines: list[str] = []
    action = "show only" if getattr(spec, "qc_invert", False) else "hide"
    factor = getattr(spec, "outlier_factor", None)
    if getattr(spec, "outlier_col", None) and factor:
        what = _label(spec.outlier_col, labels)
        lines.append(
            f"QC size outlier rule: {action} objects with {what} {_direction_text(spec.outlier_direction, factor)}"
        )
    min_len = getattr(spec, "min_track_length", None)
    if min_len and int(min_len) > 1:
        lines.append(f"QC min track length: {action} tracks shorter than {int(min_len)} timepoints")
    for pred in getattr(spec, "qc", ()) or ():
        mode = {"exclude": "hide", "only": "show only", "include": "keep"}.get(pred.mode, pred.mode)
        if pred.flag == "size_outlier":
            rule = f"{_label(pred.column, labels)} {_direction_text(pred.direction, pred.factor)}"
        elif pred.flag == "short_track":
            rule = f"tracks shorter than {pred.min_length} timepoints"
        else:
            rule = "objects touching the image border"
        lines.append(f"QC {pred.flag.replace('_', ' ')}: {mode} {rule}")
    return lines


def describe_filter_spec(
    spec: Any,
    labels: Mapping[str, str] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
) -> list[str]:
    """One human-readable line per active clause of a FilterSpec (``[]`` for an unfiltered view).

    ``labels`` maps column names to display names. ``bounds`` gives a column's
    ``(min, max)`` in the project (``"timepoint"`` included): a timepoint or numeric
    window covering it removes nothing and is left out. Covers the scope (scene,
    scenes, projects), the explicit selections (tracks, objects), every ordinary
    filter (class, timepoints, numeric windows, confidence, categories) and the QC
    rules, so the hidden-by-default rows a QC rule removes are never left unsaid.
    """
    if spec is None:
        return []
    names = {f.name for f in fields(spec)}
    labels = dict(labels or {})
    bounds = dict(bounds or {})
    lines: list[str] = []

    def get(name: str) -> Any:
        return getattr(spec, name) if name in names else None

    def narrows(column: str, lo: Any, hi: Any) -> bool:
        if column not in bounds:
            return True
        b_lo, b_hi = bounds[column]
        return (lo is not None and float(lo) > float(b_lo)) or (hi is not None and float(hi) < float(b_hi))

    if get("scene"):
        lines.append(f"Scene: {get('scene')}")
    if get("scenes"):
        lines.append(f"Scenes: {_listing(get('scenes'))}")
    if get("datasets"):
        lines.append(f"Projects: {_listing(get('datasets'))}")
    if get("track_ids"):
        lines.append(f"Tracks: {_listing(get('track_ids'))}")
    if get("object_keys"):
        lines.append(f"Selected objects: {len(get('object_keys')):,}")
    if get("classes"):
        col = _label(get("classes_column") or "predicted_class", labels)
        lines.append(f"Class ({col}): {_listing(get('classes'))}")
    if get("timepoint_range") and narrows("timepoint", *get("timepoint_range")):
        lo, hi = get("timepoint_range")
        lines.append(f"Timepoints: {_range_text(lo, hi)}")
    for col, lo, hi in get("numeric_ranges") or ():
        if narrows(col, lo, hi):
            lines.append(f"{_label(col, labels)}: {_range_text(lo, hi)}")
    for pred in get("numeric") or ():
        if pred.lo is None and pred.hi is None:
            continue
        rng = _range_text(pred.lo, pred.hi, percentile=pred.mode == "percentile")
        text = f"{_label(pred.column, labels)}: {'outside ' if pred.invert else ''}{rng}"
        lines.append(text + (" (missing values kept)" if pred.include_missing else ""))
    if get("confidence_range"):
        lo, hi = get("confidence_range")
        lines.append(f"Classifier confidence: {_range_text(lo, hi)}")
    for pred in get("categorical") or ():
        if not pred.values:
            continue
        verb = "is not" if pred.exclude else "is"
        text = f"{_label(pred.column, labels)} {verb} {_listing(pred.values)}"
        lines.append(text + (" (missing values kept)" if pred.include_missing else ""))
    lines.extend(_qc_lines(spec, labels))
    return lines


def _paper_color(layout: Mapping[str, Any]) -> str:
    """The paper colour a figure draws with: its own, else its template's."""
    paper = layout.get("paper_bgcolor")
    template = layout.get("template")
    if paper is None and isinstance(template, Mapping):
        paper = (template.get("layout") or {}).get("paper_bgcolor")
    elif paper is None and template == "plotly_dark":
        paper = "rgb(17,17,17)"
    return str(paper or "").replace(" ", "")


def snapshot_figure(figure: Any) -> dict:
    """A JSON copy of a panel figure that reads on the snapshot's white page.

    The viewer's figures are dark (``plotly_dark`` with a dark paper); one left
    transparent would put light text on white, so it gets the viewer's dark paper
    (and the dark template when it has none). Interactive-only state (``uirevision``,
    a selection, the drag mode) is dropped.
    """
    if hasattr(figure, "to_plotly_json"):
        # A plotly figure holds numpy/pandas arrays, which json's default=str would turn into "['B02' 'B03']".
        from plotly.utils import PlotlyJSONEncoder

        fig = json.loads(json.dumps(figure.to_plotly_json(), cls=PlotlyJSONEncoder))
    else:
        fig = json.loads(json.dumps(figure or {}, default=str))
    layout = fig.setdefault("layout", {})
    if _paper_color(layout) in ("", "rgba(0,0,0,0)", "transparent"):
        layout["paper_bgcolor"] = _DARK_PAPER
        layout.setdefault("template", "plotly_dark")
    for key in ("uirevision", "selections", "dragmode", "clickmode"):
        layout.pop(key, None)
    for trace in fig.get("data") or []:
        if isinstance(trace, dict):
            trace.pop("selectedpoints", None)
    return fig


def _kpi_rows(kpis: Sequence[SnapshotKpi]) -> tuple[tuple[str, str, str], ...]:
    return tuple((k.label, k.value, k.sub) for k in kpis)


def build_view_snapshot_html(
    panels: Sequence[SnapshotPanel],
    *,
    filters: Sequence[str] = (),
    kpis: Sequence[SnapshotKpi] = (),
    view_config: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    title: str = "Data Viewer snapshot",
    subtitle: str = "",
    generated_at: str | None = None,
) -> str:
    """One self-contained HTML document holding the whole view.

    Sections: the view summary (KPI cards and active filters), one figure or table
    per panel, the view config JSON, and the provenance. plotly.js is inlined once,
    so the file opens offline from any folder.
    """
    summary: list[Any] = []
    if kpis:
        summary.append(ReportTable(("KPI", "Value", "Detail"), _kpi_rows(kpis), caption="KPI cards", sortable=False))
    if filters:
        summary.append(BulletList(tuple(filters)))
    else:
        summary.append(Paragraph("No filters are active: every object in scope is shown."))
    sections = [ReportSection("view", "View", tuple(summary), lead="KPIs and the filters every panel was drawn with.")]

    blocks: list[Any] = []
    for panel in panels:
        caption = f"{panel.title} ({panel.kind})" + (f" · {panel.note}" if panel.note else "")
        if panel.figure is not None:
            blocks.append(Figure(snapshot_figure(panel.figure), caption=caption))
        elif panel.table is not None:
            columns, rows = panel.table
            blocks.append(ReportTable(tuple(str(c) for c in columns), tuple(tuple(r) for r in rows), caption=caption))
        else:
            blocks.append(Callout(f"{caption}: not captured in this snapshot.", tone="info"))
    if not blocks:
        blocks.append(Paragraph("The view had no panels."))
    sections.append(ReportSection("panels", "Panels", tuple(blocks), lead=f"{len(panels)} panel(s), in grid order."))

    if view_config:
        sections.append(
            ReportSection(
                "view-config",
                "View config",
                (
                    Paragraph("Import this JSON with Views → Import from file to restore the layout and filters."),
                    CodeBlock(
                        json.dumps(view_config, indent=1, sort_keys=True, default=str), caption="view_config.json"
                    ),
                ),
            )
        )
    return render_document(title, sections, subtitle=subtitle, provenance=provenance, generated_at=generated_at)


def _slug(text: str, fallback: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()[:40] or fallback


def _kpis_csv(kpis: Sequence[SnapshotKpi]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["label", "value", "detail"])
    writer.writerows(_kpi_rows(kpis))
    return buf.getvalue()


def write_view_snapshot(
    out_dir: str | Path,
    basename: str,
    document: str,
    *,
    fmt: str = "html",
    panels: Sequence[SnapshotPanel] = (),
    filters: Sequence[str] = (),
    kpis: Sequence[SnapshotKpi] = (),
    view_config: Mapping[str, Any] | None = None,
) -> Path:
    """Write the snapshot as ``<basename>.html``, or ``<basename>.zip`` with the parts beside it.

    The zip holds ``snapshot.html`` (the document), ``figures/NN_<title>.json`` (each
    panel figure, re-openable with ``plotly.io.read_json``), ``filters.txt``,
    ``kpis.csv``, ``view_config.json`` and ``manifest.json`` (what each panel became).
    """
    if fmt not in SNAPSHOT_FORMATS:
        raise ValueError(f"Unsupported snapshot format {fmt!r}. Use 'html' or 'zip'.")
    name = Path(basename).name
    if not name or name in (".", ".."):
        raise ValueError(f"Invalid snapshot basename {basename!r}: give a file stem with no path separators.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if fmt == "html":
        return write_document(out / f"{name}.html", document)
    path = out / f"{name}.zip"
    manifest: list[dict[str, Any]] = []
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("snapshot.html", document)
        for index, panel in enumerate(panels, 1):
            entry: dict[str, Any] = {"title": panel.title, "kind": panel.kind, "note": panel.note}
            if panel.figure is not None:
                member = f"figures/{index:02d}_{_slug(panel.title, panel.kind)}.json"
                zf.writestr(member, json.dumps(snapshot_figure(panel.figure), default=str))
                entry["figure"] = member
            elif panel.table is not None:
                entry["table_rows"] = len(panel.table[1])
            manifest.append(entry)
        zf.writestr("filters.txt", "\n".join(filters) + ("\n" if filters else ""))
        zf.writestr("kpis.csv", _kpis_csv(kpis))
        zf.writestr("view_config.json", json.dumps(view_config or {}, indent=1, sort_keys=True, default=str))
        zf.writestr("manifest.json", json.dumps({"panels": manifest}, indent=1))
    return path
