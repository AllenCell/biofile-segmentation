"""Write a batch-QC report: one offline HTML file plus JSON, CSV and Markdown.

:func:`export_report` turns a :class:`~bfs2.analytics.batch_qc.types.BatchQCReport`
into a report directory:

- ``report.html`` -- self-contained (plotly.js embedded once), opens offline,
  prints to PDF from the browser. Sections: at a glance, batch inventory with
  batch metadata, data completeness, per-feature batch effects, design and
  confounding, multivariate mixing (PCA views coloured by batch and biology
  when the cell table is passed), classifier transfer (when a
  leave-one-batch-out result is passed), recommendations with the exact
  transform and its measured effect, corrections before and after, methods and
  thresholds, provenance.
- ``report.json`` -- the report itself; :func:`load_report` reads it back equal.
- ``provenance.json`` -- BFS2 version, git state, inputs with sizes, mtimes and
  hashes, and hashes of the run parameters and rubric.
- ``per_feature.csv``, ``groups.csv``, ``completeness.csv``,
  ``corrections.csv`` -- every table in full (the HTML shows the top rows).
- ``recommendations.md`` -- the recommendations as text, for a ticket or chat.
- ``figures/*.png`` -- only when ``"png"`` is requested and kaleido can render.

Every severity label is printed next to its number and the rubric cut-off
that produced it. Nothing is ever overwritten: the report directory must be
new or empty, and :func:`zip_report` refuses an existing archive.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import shutil
import sys
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import bfs2
from bfs2.analytics.batch_qc.corrections import InputFile
from bfs2.analytics.batch_qc.metrics import batch_labels, sample_per_batch
from bfs2.analytics.batch_qc.mixing import robust_pooled_z
from bfs2.analytics.batch_qc.recommend import command_shell_label, group_label
from bfs2.analytics.batch_qc.severity import grade
from bfs2.analytics.batch_qc.types import (
    GRADES,
    BatchQCReport,
    CompletenessStat,
    FeatureStat,
    GroupStat,
    Recommendation,
    SeverityRubric,
    _jsonable,
)
from bfs2.analytics.report_html import (
    Badge,
    Block,
    BulletList,
    Callout,
    Cell,
    CodeBlock,
    Figure,
    KeyValues,
    Paragraph,
    ReportSection,
    ReportTable,
    Subheading,
    format_value,
    quantile_box_trace,
    render_document,
    scatter_trace_type,
    write_document,
)
from bfs2.classification.multi_project import DEFAULT_BATCH_EFFECT_THRESHOLD
from bfs2.io.manifest import get_git_info, hash_dict, hash_file
from bfs2.types.requests import as_literal

logger = logging.getLogger(__name__)

REPORT_FORMATS = ("html", "json", "csv", "md", "png")
DEFAULT_FORMATS = ("html", "json", "csv", "md")
HashMode = Literal["fast", "full", "none"]
HASH_MODES: tuple[HashMode, ...] = ("fast", "full", "none")

REPORTS_DIR_NAME = "batch_qc_reports"
REPORT_HTML = "report.html"
REPORT_JSON = "report.json"
PROVENANCE_JSON = "provenance.json"
RECOMMENDATIONS_MD = "recommendations.md"
CSV_NAMES = {
    "per_feature": "per_feature.csv",
    "groups": "groups.csv",
    "completeness": "completeness.csv",
    "corrections": "corrections.csv",
}
FIGURES_DIR = "figures"
# Held by the one export writing a report directory; removed when it finishes.
_CLAIM_NAME = ".export-in-progress"

#: Rows of the per-feature and completeness tables shown in the HTML (the CSVs hold all).
HTML_TOP_ROWS = 50
#: Features drawn as per-batch boxes.
TOP_FEATURE_BOXES = 6
#: Feature groups drawn as PCA views.
MAX_VIEW_GROUPS = 6
#: Colours per categorical legend before the rest is drawn as "other".
MAX_LEGEND_LEVELS = 12
_FAST_HASH_CHUNK = 1 << 20

_GRADE_TONE = {"none": "good", "mild": "info", "moderate": "warn", "severe": "bad", "n/a": "neutral"}
_ATTRIBUTION = {
    "technical-confirmed": ("technical, confirmed by bridge units", "bad"),
    "technical-likely": ("technical, likely (no bridge unit)", "warn"),
    "between-unit": ("between units, not technical", "info"),
    "unattributable": ("unattributable", "neutral"),
    "none": ("none", "good"),
}
_ACTION_TONE = {"correct": "info", "reprocess": "warn", "design": "bad", "none": "good"}
_PALETTE = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#393b79",
    "#637939",
)
_NORMAL_QUARTILE = 0.6745  # quartile of a standard normal, in SDs
_NORMAL_FENCE = _NORMAL_QUARTILE + 1.5 * 2 * _NORMAL_QUARTILE  # Tukey fence of a normal, in SDs

_REFERENCES = (
    "Cohen J. (1988) Statistical Power Analysis for the Behavioral Sciences, 2nd ed. -- eta-squared conventions "
    "0.01 / 0.06 / 0.14 used for the eps2 grades.",
    "Tomczak M., Tomczak E. (2014) The need to report effect size estimates revisited. Trends Sport Sci 1:19-25 -- "
    "Kruskal-Wallis epsilon-squared, H / (n - 1).",
    "Korsunsky I. et al. (2019) Fast, sensitive and accurate integration of single-cell data with Harmony. "
    "Nat Methods 16:1289-1296 -- the local inverse Simpson index (iLISI).",
    "Johnson W.E., Li C., Rabinovic A. (2007) Adjusting batch effects in microarray expression data using "
    "empirical Bayes methods. Biostatistics 8:118-127 -- ComBat (BFS2's own implementation).",
    "Bolstad B.M. et al. (2003) A comparison of normalization methods for high density oligonucleotide array data "
    "based on variance and bias. Bioinformatics 19:185-193 -- quantile normalization.",
    "Cramer H. (1946) Mathematical Methods of Statistics -- Cramer's V for batch against biology.",
)


# ---------------------------------------------------------------------------- results


@dataclass(frozen=True)
class ExportedReport:
    """What :func:`export_report` wrote.

    ``files`` maps a role (``html``, ``json``, ``provenance``, ``per_feature``,
    ``groups``, ``completeness``, ``corrections``, ``recommendations``,
    ``png:<name>``) to its path; ``skipped`` maps a requested format that could
    not be written to the reason.
    """

    directory: Path
    files: dict[str, Path] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)

    @property
    def html(self) -> Path | None:
        return self.files.get("html")


# ---------------------------------------------------------------------------- small helpers


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _grade_badge(value: str) -> Badge:
    rank = GRADES.index(value) if value in GRADES else None
    return Badge(value, _GRADE_TONE.get(value, "neutral"), sort_key=rank)


def _graded(value: float | None, thresholds: tuple[float, float, float]) -> Badge:
    return _grade_badge(grade(value, thresholds))


def _attribution_badge(attribution: str) -> Badge:
    text, tone = _ATTRIBUTION.get(attribution, (attribution, "neutral"))
    return Badge(text, tone)


def _bands(thresholds: tuple[float, float, float]) -> str:
    a, b, c = thresholds
    return f"none < {a:g} <= mild < {b:g} <= moderate < {c:g} <= severe"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _listed(items: Sequence[Any], limit: int = 8) -> str:
    shown = ", ".join(str(i) for i in items[:limit])
    return shown + (f" and {len(items) - limit} more" if len(items) > limit else "")


def _grade_rank(group: GroupStat) -> int:
    return GRADES.index(group.grade) if group.grade in GRADES else -1


def _mixing_by_group(report: BatchQCReport) -> dict[tuple[str, str], Any]:
    return {(m.group, m.metric): m for m in report.mixing}


def _evaluations(report: BatchQCReport) -> list[dict[str, Any]]:
    """Every evaluated correction candidate, from the recommendations' evidence."""
    found: list[dict[str, Any]] = []
    for rec in report.recommendations:
        found.extend(rec.evidence.get("evaluations", []) or [])
    return found


def _round(values: np.ndarray, digits: int = 3) -> list[float | None]:
    return [None if not np.isfinite(v) else round(float(v), digits) for v in values]


def default_report_dir(home: str | Path, *, now: datetime | None = None) -> Path:
    """``<home>/batch_qc_reports/<YYYYmmdd_HHMMSS>``, the directory for one report."""
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    return Path(home) / REPORTS_DIR_NAME / stamp


# ---------------------------------------------------------------------------- provenance


def _fast_hash(path: Path, size: int) -> str:
    digest = hashlib.sha256(str(size).encode("ascii"))
    with open(path, "rb") as handle:
        digest.update(handle.read(_FAST_HASH_CHUNK))
        if size > 2 * _FAST_HASH_CHUNK:
            handle.seek(size - _FAST_HASH_CHUNK)
            digest.update(handle.read(_FAST_HASH_CHUNK))
        else:
            digest.update(handle.read())
    return digest.hexdigest()


def _describe_input(item: InputFile | str | Path, hash_mode: HashMode) -> dict[str, Any]:
    recorded = item if isinstance(item, InputFile) else InputFile.from_path(item)
    entry: dict[str, Any] = recorded.to_dict()
    path = Path(recorded.path)
    if not path.is_file():
        entry["note"] = "missing when the report was written"
        return entry
    info = path.stat()
    if recorded.mtime_ns is not None and info.st_mtime_ns != recorded.mtime_ns:
        entry["note"] = "modified after it was read; the hash describes the current file"
    if hash_mode == "fast":
        entry["sha256_fast"] = _fast_hash(path, info.st_size)
    elif hash_mode == "full":
        entry["sha256"] = hash_file(path)
    return entry


def report_provenance(
    report: BatchQCReport,
    *,
    inputs: Sequence[InputFile | str | Path] = (),
    hash_inputs: str = "fast",
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Who and what produced ``report``: BFS2 version, git state, inputs and their hashes.

    ``hash_inputs``: ``fast`` hashes each input's size plus its first and last
    1 MiB (labelled ``sha256_fast``; enough to notice a replaced file, seconds
    on network shares), ``full`` the whole file (``sha256``), ``none`` skips it.
    Pass :class:`~bfs2.analytics.batch_qc.corrections.InputFile` records taken
    when the tables were read, so a file changed since is noted.
    """
    mode = as_literal(hash_inputs, HASH_MODES, field="hash_inputs")
    hash_methods = {
        "fast": "sha256_fast: sha256 of the size in bytes, the first 1 MiB and the last 1 MiB",
        "full": "sha256 of the whole file",
        "none": "not hashed",
    }
    return {
        "generated_at": generated_at or datetime.now().isoformat(timespec="seconds"),
        "generator": "bfs2.analytics.batch_qc.report",
        "bfs2_version": bfs2.__version__,
        "git": get_git_info(Path(bfs2.__file__).resolve().parent),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "report_schema_version": report.schema_version,
        "report_params_hash": hash_dict(report.params),
        "rubric_hash": hash_dict(report.rubric.to_dict()),
        "input_hash_method": hash_methods[mode],
        "inputs": [_describe_input(item, mode) for item in inputs],
    }


# ---------------------------------------------------------------------------- tables (CSV)


def per_feature_table(report: BatchQCReport) -> pd.DataFrame:
    """One row per scored feature: effect sizes, grade, unit omega2, per-batch n/median/robust SD."""
    units = {u.feature: u for u in report.units}
    rows: list[dict[str, Any]] = []
    for stat in report.features:
        unit = units.get(stat.feature)
        row: dict[str, Any] = {
            "feature": stat.feature,
            "group": stat.group,
            "n": stat.n,
            "eps2": stat.eps2,
            "grade": grade(stat.eps2, report.rubric.eps2),
            "rsmd": stat.rsmd,
            "ks_max": stat.ks_max,
            "log2_median_ratio": stat.log2_median_ratio,
            "median_shift_mad": stat.median_shift_mad,
            "scale_ratio": stat.scale_ratio,
            "multiplicative": stat.multiplicative,
            "unit_omega2": unit.omega2 if unit else None,
            "n_units": unit.n_units if unit else None,
            "flags": ";".join(stat.flags),
        }
        for batch in report.batches:
            row[f"n[{batch}]"] = stat.batch_n.get(batch)
            row[f"median[{batch}]"] = stat.batch_median.get(batch)
            row[f"robust_sd[{batch}]"] = stat.batch_mad.get(batch)
        rows.append(row)
    columns = [
        "feature",
        "group",
        "n",
        "eps2",
        "grade",
        "rsmd",
        "ks_max",
        "log2_median_ratio",
        "median_shift_mad",
        "scale_ratio",
        "multiplicative",
        "unit_omega2",
        "n_units",
        "flags",
        *(f"{kind}[{b}]" for b in report.batches for kind in ("n", "median", "robust_sd")),
    ]
    return pd.DataFrame(rows, columns=columns)


def groups_table(report: BatchQCReport) -> pd.DataFrame:
    """One row per feature group: grade, attribution and every number behind them."""
    columns = [
        "group",
        "kind",
        "channel",
        "n_features",
        "grade",
        "attribution",
        "eps2_median",
        "rsmd_median",
        "ks_median",
        "abs_log2_ratio_median",
        "unit_omega2_median",
        "bridge_residual",
        "classifier_skill",
        "ilisi",
        "acquisition_sensitive",
        "reasons",
    ]
    rows = [
        {**{c: getattr(g, c) for c in columns if c != "reasons"}, "reasons": "; ".join(g.reasons)}
        for g in report.groups
    ]
    return pd.DataFrame(rows, columns=columns)


def completeness_table(report: BatchQCReport) -> pd.DataFrame:
    """Missing and zero rates per measured column and batch, with the flags they raised."""
    rows: list[dict[str, Any]] = []
    for stat in report.completeness:
        row: dict[str, Any] = {
            "feature": stat.feature,
            "processing_suspect": stat.processing_suspect,
            "flags": ";".join(stat.flags),
            "constant_in": ";".join(stat.constant_in),
        }
        for batch in report.batches:
            row[f"nan_rate[{batch}]"] = stat.nan_rate.get(batch)
            row[f"zero_rate[{batch}]"] = stat.zero_rate.get(batch)
        rows.append(row)
    columns = [
        "feature",
        "processing_suspect",
        "flags",
        "constant_in",
        *(f"{kind}[{b}]" for b in report.batches for kind in ("nan_rate", "zero_rate")),
    ]
    return pd.DataFrame(rows, columns=columns)


_METRICS = ("eps2_median", "bridge_residual", "classifier_skill", "ilisi", "biology_eps2")


def corrections_table(report: BatchQCReport) -> pd.DataFrame:
    """Every evaluated correction candidate: the group's numbers before and after it."""
    rows: list[dict[str, Any]] = []
    for evaluation in _evaluations(report):
        row: dict[str, Any] = {
            "group": evaluation.get("group"),
            "method": evaluation.get("method"),
            "rank": evaluation.get("rank"),
            "n_features": len(evaluation.get("columns") or ()),
            "residual_metric": evaluation.get("residual_metric"),
        }
        for metric in _METRICS:
            row[f"{metric}_before"] = (evaluation.get("before") or {}).get(metric)
            row[f"{metric}_after"] = (evaluation.get("after") or {}).get(metric)
        row.update(
            {
                "resolved": evaluation.get("resolved"),
                "improved": evaluation.get("improved"),
                "harms": "; ".join(evaluation.get("harms") or ()),
                "worsened_features": ";".join(evaluation.get("worsened_features") or ()),
                "error": evaluation.get("error"),
                "seconds": evaluation.get("seconds"),
            }
        )
        rows.append(row)
    columns = [
        "group",
        "method",
        "rank",
        "n_features",
        "residual_metric",
        *(f"{m}_{when}" for m in _METRICS for when in ("before", "after")),
        "resolved",
        "improved",
        "harms",
        "worsened_features",
        "error",
        "seconds",
    ]
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------- figures


def _bar_layout(title: str, y_title: str, **extra: Any) -> dict[str, Any]:
    return {
        "title": {"text": title},
        "yaxis": {"title": {"text": y_title}, "rangemode": "tozero"},
        "barmode": "group",
        "margin": {"l": 60, "r": 20, "t": 50, "b": 60},
        "legend": {"orientation": "h", "y": -0.2},
        **extra,
    }


def group_eps2_figure(report: BatchQCReport) -> dict[str, Any]:
    """Median eps2 across batches next to the bridge eps2 (same unit, two batches), per group."""
    labels = [g.group for g in report.groups]
    lines = [
        {
            "type": "line",
            "xref": "paper",
            "x0": 0,
            "x1": 1,
            "y0": cut,
            "y1": cut,
            "line": {"dash": "dot", "width": 1, "color": colour},
        }
        for cut, colour in zip(report.rubric.eps2, ("#0969da", "#9a6700", "#cf222e"), strict=True)
    ]
    return {
        "data": [
            {
                "type": "bar",
                "name": "median eps2 across batches",
                "x": labels,
                "y": [g.eps2_median for g in report.groups],
                "marker": {"color": "#8c959f"},
            },
            {
                "type": "bar",
                "name": "bridge eps2 (same unit, two batches)",
                "x": labels,
                "y": [g.bridge_residual for g in report.groups],
                "marker": {"color": "#cf222e"},
            },
        ],
        "layout": _bar_layout("Batch effect by feature group", "eps2", shapes=lines),
    }


def pairwise_shift_figure(report: BatchQCReport) -> dict[str, Any] | None:
    """Heatmap: feature group x batch pair, median robust SMD between the two batches."""
    batches = list(report.batches)
    pairs = [(a, b) for i, a in enumerate(batches) for b in batches[i + 1 :]]
    by_group: dict[str, list[FeatureStat]] = {}
    for stat in report.features:
        by_group.setdefault(stat.group, []).append(stat)
    groups = [g.group for g in report.groups if g.group in by_group]
    if not pairs or not groups:
        return None
    z: list[list[float | None]] = []
    for name in groups:
        row: list[float | None] = []
        for a, b in pairs:
            values = []
            for stat in by_group[name]:
                ma, mb = stat.batch_median.get(a), stat.batch_median.get(b)
                sa, sb = stat.batch_mad.get(a), stat.batch_mad.get(b)
                if ma is None or mb is None or sa is None or sb is None:
                    continue
                spread = float(np.sqrt((sa**2 + sb**2) / 2))
                if spread > 0:
                    values.append(abs(ma - mb) / spread)
            row.append(round(float(np.median(values)), 3) if values else None)
        z.append(row)
    return {
        "data": [
            {
                "type": "heatmap",
                "x": [f"{a} vs {b}" for a, b in pairs],
                "y": groups,
                "z": z,
                "colorscale": "Reds",
                "zmin": 0,
                "colorbar": {"title": {"text": "robust SMD"}},
                "texttemplate": "%{z:.2f}",
                "hovertemplate": "%{y}<br>%{x}<br>robust SMD %{z:.3f}<extra></extra>",
            }
        ],
        "layout": {
            "title": {"text": "Shift between each pair of batches, by feature group"},
            "margin": {"l": 120, "r": 20, "t": 50, "b": 80},
            "yaxis": {"autorange": "reversed"},
        },
    }


def feature_box_figure(stat: FeatureStat, batches: Sequence[str]) -> dict[str, Any]:
    """Per-batch box for one feature, drawn from its batch medians and robust SDs."""
    traces = []
    for index, batch in enumerate(batches):
        median, sd = stat.batch_median.get(batch), stat.batch_mad.get(batch)
        if median is None or sd is None or not np.isfinite([median, sd]).all():
            continue
        traces.append(
            quantile_box_trace(
                batch,
                q1=median - _NORMAL_QUARTILE * sd,
                median=median,
                q3=median + _NORMAL_QUARTILE * sd,
                lowerfence=median - _NORMAL_FENCE * sd,
                upperfence=median + _NORMAL_FENCE * sd,
                color=_PALETTE[index % len(_PALETTE)],
            )
        )
    return {
        "data": traces,
        "layout": {
            "title": {"text": f"{stat.feature} (eps2 {_num(stat.eps2)})", "font": {"size": 12}},
            "margin": {"l": 60, "r": 10, "t": 40, "b": 40},
            "height": 300,
        },
    }


def evaluation_figure(group: str, evaluations: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Grouped bars: the group's residual, classifier skill and iLISI before and after each candidate.

    Candidates that failed (an ``error``) have nothing to draw and are left out; None when none ran.
    """
    evaluations = [e for e in evaluations if not e.get("error")]
    if not evaluations:
        return None
    first = evaluations[0]
    residual = str(first.get("residual_metric") or "bridge_residual")
    metrics = (residual, "classifier_skill", "ilisi")
    names = {
        "bridge_residual": "bridge eps2 (lower is better)",
        "eps2_median": "median eps2 (lower is better)",
        "classifier_skill": "classifier skill (lower is better)",
        "ilisi": "iLISI (higher is better)",
    }
    x = [names[m] for m in metrics]
    before = first.get("before") or {}
    data = [
        {"type": "bar", "name": "before", "x": x, "y": [before.get(m) for m in metrics], "marker": {"color": "#8c959f"}}
    ]
    for index, evaluation in enumerate(evaluations):
        after = evaluation.get("after") or {}
        rank = evaluation.get("rank")
        data.append(
            {
                "type": "bar",
                "name": f"{evaluation.get('method')}{f' (rank {rank})' if rank else ' (rejected)'}",
                "x": x,
                "y": [after.get(m) for m in metrics],
                "marker": {"color": _PALETTE[index % len(_PALETTE)]},
            }
        )
    return {"data": data, "layout": _bar_layout(f"{group}: before and after each candidate correction", "value")}


def _legend_traces(
    xy: np.ndarray, labels: np.ndarray, levels: Sequence[str], title: str, var: np.ndarray
) -> dict[str, Any]:
    kind = scatter_trace_type(len(labels))
    data = []
    for index, level in enumerate(levels):
        mask = labels == level
        if not mask.any():
            continue
        data.append(
            {
                "type": kind,
                "mode": "markers",
                "name": f"{level} ({int(mask.sum())})",
                "x": _round(xy[mask, 0]),
                "y": _round(xy[mask, 1]),
                "marker": {"size": 4, "opacity": 0.6, "color": _PALETTE[index % len(_PALETTE)]},
                "hoverinfo": "name",
            }
        )
    return {
        "data": data,
        "layout": {
            "title": {"text": title, "font": {"size": 13}},
            "xaxis": {"title": {"text": f"PC1 ({var[0]:.0%})"}, "zeroline": False},
            "yaxis": {"title": {"text": f"PC2 ({var[1]:.0%})" if var.size > 1 else "PC2"}, "zeroline": False},
            "margin": {"l": 60, "r": 10, "t": 40, "b": 50},
            "legend": {"itemsizing": "constant"},
            "height": 420,
        },
    }


def _capped_levels(values: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Text labels with all but the most common ``MAX_LEGEND_LEVELS - 1`` levels folded into 'other'."""
    text = np.array(["(missing)" if pd.isna(v) else str(v) for v in values], dtype=object)
    counts = pd.Series(text).value_counts()
    if len(counts) <= MAX_LEGEND_LEVELS:
        return text, sorted(counts.index)
    keep = list(counts.index[: MAX_LEGEND_LEVELS - 1])
    text = np.where(np.isin(text, keep), text, "other")
    return text, sorted(keep) + ["other"]


def biology_column(report: BatchQCReport, frame: pd.DataFrame | None = None) -> str | None:
    """The biology column views are coloured by: the one corrections were judged on, else the first present."""
    chosen = report.params.get("evaluation_biology_column")
    candidates = [chosen] if chosen else []
    candidates += list(report.params.get("biology_columns") or [])
    for column in candidates:
        if column and (frame is None or column in frame.columns):
            return str(column)
    return None


def pca_views(
    report: BatchQCReport,
    frame: pd.DataFrame,
    *,
    cells_per_batch: int = 1000,
    seed: int | None = None,
    max_groups: int = MAX_VIEW_GROUPS,
) -> tuple[list[Figure], list[str]]:
    """PC1/PC2 of each feature group (worst grade first), coloured by batch and by biology.

    Uses the same embedding as the mixing metrics: a seeded per-batch sample,
    pooled robust z (NaN as the median, clipped), then PCA. Returns the figures
    and notes for groups that could not be drawn.
    """
    if cells_per_batch < 1:
        raise ValueError(f"cells_per_batch must be >= 1, got {cells_per_batch}.")
    seed = int(report.params.get("seed", 0)) if seed is None else seed
    sample = sample_per_batch(frame, report.batch_column, cells_per_batch, seed=seed)
    labels = batch_labels(sample, report.batch_column)
    biology = biology_column(report, sample)
    bio_labels, bio_levels = _capped_levels(sample[biology].to_numpy(dtype=object)) if biology else (None, [])
    figures: list[Figure] = []
    notes: list[str] = []
    ordered = sorted(report.groups, key=lambda g: (-_grade_rank(g), g.group))
    for group in ordered[:max_groups]:
        columns = [c for c in group.features if c in sample.columns]
        if len(columns) < 2:
            notes.append(f"{group.group}: {len(columns)} feature column(s) in the table; a view needs two.")
            continue
        values = sample.loc[:, columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        z = robust_pooled_z(values)
        pca = PCA(n_components=2, random_state=seed)
        xy = pca.fit_transform(z)
        var = pca.explained_variance_ratio_
        title = f"{group_label(group.group)} ({len(columns)} features, grade {group.grade})"
        figures.append(
            Figure(
                _legend_traces(xy, labels, list(report.batches), f"{title}: coloured by batch", var),
                caption=f"{group.group}: PCA of the pooled robust z-scores, coloured by {report.batch_column}.",
                half=True,
            )
        )
        if biology and bio_labels is not None:
            figures.append(
                Figure(
                    _legend_traces(xy, bio_labels, bio_levels, f"{title}: coloured by {biology}", var),
                    caption=f"{group.group}: the same view coloured by {biology}.",
                    half=True,
                )
            )
    if len(ordered) > max_groups:
        notes.append(
            f"{len(ordered) - max_groups} more group(s) not drawn: {_listed([g.group for g in ordered[max_groups:]])}."
        )
    if biology is None:
        notes.append(
            "No biology column ("
            + (", ".join(report.params.get("biology_columns") or []) or "none configured")
            + ") is in the table, so the views are coloured by batch only."
        )
    return figures, notes


# ---------------------------------------------------------------------------- sections


def _rubric_sentence(rubric: SeverityRubric) -> str:
    return (
        f"Grades: eps2 {_bands(rubric.eps2)}; batch-classifier skill {_bands(rubric.classifier_skill)}; unit "
        f"omega2 {_bands(rubric.unit_omega2)}. A group's grade is the worse of its eps2 and classifier-skill "
        "grades. These cut-offs are defaults, not facts: edit the rubric to regrade without recomputing."
    )


def _summary_section(report: BatchQCReport) -> ReportSection:
    rubric = report.rubric
    mixing = _mixing_by_group(report)
    skills = [(g, mixing.get((g.group, "classifier_skill"))) for g in report.groups]
    worst = max(
        ((g, m) for g, m in skills if m is not None and m.value is not None),
        key=lambda gm: gm[1].value or 0.0,
        default=None,
    )
    kinds: dict[str, int] = {}
    for rec in report.recommendations:
        kinds[rec.action_kind] = kinds.get(rec.action_kind, 0) + 1
    suspects = sum(1 for c in report.completeness if c.processing_suspect)
    zero_inflated = sum(1 for c in report.completeness if "zero_inflated" in c.flags)
    items: list[tuple[str, Cell]] = [
        ("Overall", _grade_badge(report.overall_grade)),
        ("Worst group", report.overall_group or "none"),
        ("Batches", f"{len(report.batches)} ({', '.join(report.batches)}) by {report.batch_column}"),
        ("Objects", sum(report.batch_n.values())),
        ("Features scored", f"{len(report.features)} in {len(report.groups)} groups"),
        ("Columns checked for completeness", len(report.completeness)),
        ("Processing suspects / zero-inflated", f"{suspects} / {zero_inflated}"),
        (
            "Bridge units",
            ", ".join(f"{b.label} ({', '.join(b.batches)})" for b in report.design.bridges)
            if report.design and report.design.bridges
            else "none",
        ),
    ]
    if worst is not None:
        group, stat = worst
        balanced, chance = stat.details.get("balanced_accuracy"), stat.details.get("chance")
        items.append(
            (
                "Batch classifier",
                f"predicts the batch of a cell with balanced accuracy {_num(balanced, 2)} against chance "
                f"{_num(chance, 2)} (skill {_num(stat.value, 2)}, {group.group})",
            )
        )
    items.append(("Recommendations", ", ".join(f"{n} {kind}" for kind, n in sorted(kinds.items())) or "none"))
    blocks: list[Block] = [
        Callout(
            report.overall_reason or "No feature group could be graded.",
            tone=_GRADE_TONE.get(report.overall_grade, "neutral"),
            title=f"Overall: {report.overall_grade}.",
        ),
        KeyValues(tuple(items)),
        Paragraph(_rubric_sentence(rubric)),
    ]
    rows: list[tuple[Cell, ...]] = [
        (
            g.group,
            g.kind,
            g.channel,
            g.n_features,
            _grade_badge(g.grade),
            _attribution_badge(g.attribution),
            g.eps2_median,
            g.bridge_residual,
            g.classifier_skill,
            g.ilisi,
            g.unit_omega2_median,
            g.acquisition_sensitive,
            "; ".join(g.reasons),
        )
        for g in report.groups
    ]
    blocks.append(
        ReportTable(
            (
                "Group",
                "Kind",
                "Channel",
                "Features",
                "Grade",
                "Attribution",
                "Median eps2",
                "Bridge eps2",
                "Classifier skill",
                "iLISI",
                "Unit omega2",
                "Setting differs",
                "Why",
            ),
            tuple(rows),
            caption="Feature groups. Bridge eps2 compares the same unit imaged in two batches, so only imaging can "
            "move it; 'setting differs' means the channel's acquisition setting differs between batches.",
        )
    )
    if report.groups:
        blocks.append(
            Figure(
                group_eps2_figure(report),
                caption="Dotted lines: the mild, moderate and severe eps2 cut-offs. A group that differs across "
                "batches but not on its bridge units differs between the samples each batch imaged, not by imaging.",
            )
        )
    if report.warnings:
        blocks += [Subheading("Warnings"), BulletList(tuple(report.warnings))]
    return ReportSection("summary", "At a glance", tuple(blocks), lead="The verdict and the numbers behind it.")


def _inventory_section(report: BatchQCReport, provenance: Mapping[str, Any]) -> ReportSection:
    metadata: Mapping[str, Mapping[str, Any]] = report.params.get("batch_metadata") or {}
    seg = report.segmentation
    meta_columns = list(metadata)
    rows: list[tuple[Cell, ...]] = []
    for batch in report.batches:
        rows.append(
            (
                batch,
                report.batch_n.get(batch),
                seg.batch_units.get(batch) if seg else None,
                seg.batch_median_count.get(batch) if seg else None,
                _pct(seg.batch_volume_missing_rate.get(batch)) if seg and seg.volume_column else None,
                *(metadata[c].get(batch) for c in meta_columns),
            )
        )
    columns = (
        "Batch",
        "Objects",
        f"Units ({seg.unit_column})" if seg else "Units",
        "Median objects per unit",
        "Objects without volume",
        *(c.removeprefix("Metadata_") for c in meta_columns),
    )
    blocks: list[Block] = [
        ReportTable(
            columns,
            tuple(rows),
            caption="Batch metadata: Metadata_* columns holding one value per batch. Columns that vary within a "
            "batch (well, stage position) describe units and are not listed.",
        )
    ]
    inputs = provenance.get("inputs") or []
    if inputs:
        blocks.append(Subheading("Input tables"))
        blocks.append(
            ReportTable(
                ("Dataset", "Path", "Size (MB)", "Modified", "Chain", "Hash", "Note"),
                tuple(
                    (
                        entry.get("dataset_id"),
                        entry.get("path"),
                        None if entry.get("size") is None else round(entry["size"] / 1e6, 1),
                        entry.get("mtime"),
                        entry.get("chain"),
                        (entry.get("sha256_fast") or entry.get("sha256") or "")[:16],
                        entry.get("note") or "",
                    )
                    for entry in inputs
                ),
                caption=str(provenance.get("input_hash_method", "")),
            )
        )
    params = report.params
    control = params.get("control")
    sensitive = params.get("sensitive_channels") or {}
    blocks.append(Subheading("Run settings"))
    blocks.append(
        KeyValues(
            (
                ("Batch column", report.batch_column),
                ("Unit column", params.get("unit_column")),
                ("Bridge columns", ", ".join(params.get("bridge_columns") or []) or None),
                ("Biology columns", ", ".join(params.get("biology_columns") or []) or None),
                ("Control", f"{control[0]} = {control[1]}" if control else None),
                ("Cells per batch (effect sizes)", params.get("max_cells_per_batch")),
                ("Cells per batch (mixing)", params.get("mixing_cells_per_batch")),
                ("Volume column", params.get("volume_column")),
                ("Corrections evaluated", params.get("evaluate")),
                ("Seed", params.get("seed")),
                (
                    "Channels whose settings differ",
                    "; ".join(f"{ch}: {', '.join(keys)}" for ch, keys in sensitive.items()) or "none",
                ),
            )
        )
    )
    return ReportSection("inventory", "Batch inventory", tuple(blocks), lead="What was compared, and how it was run.")


def _flag_kind(flag: str) -> str:
    return flag.split(":", 1)[0]


def _zero_spread(stat: CompletenessStat) -> float:
    rates = [r for r in stat.zero_rate.values() if r is not None]
    return max(rates) - min(rates) if rates else 0.0


def _completeness_section(report: BatchQCReport) -> ReportSection:
    rubric = report.rubric
    flagged = [c for c in report.completeness if c.flags]
    kinds: dict[str, int] = {}
    for stat in flagged:
        for kind in {_flag_kind(f) for f in stat.flags}:
            kinds[kind] = kinds.get(kind, 0) + 1
    blocks: list[Block] = [
        KeyValues(
            (
                ("Measured columns checked", len(report.completeness)),
                ("Columns with a flag", len(flagged)),
                *((f"Flag {kind}", n) for kind, n in sorted(kinds.items())),
                ("Processing suspects", sum(1 for c in flagged if c.processing_suspect)),
                ("Dropped before scoring", len(report.dropped_features)),
            )
        ),
        Paragraph(
            "missing_in / all_zero_in / constant_in make a column a processing suspect: a pipeline or schema "
            f"difference, never normalised. high_nan_in: more than {rubric.nan_rate:.0%} missing in a batch. "
            f"zero_inflated: the share of exact zeros differs between batches by more than "
            f"{rubric.zero_inflation_delta:.0%}."
        ),
    ]
    if flagged:
        ordered = sorted(flagged, key=lambda c: (-len(c.flags), c.feature))[:HTML_TOP_ROWS]
        rows: list[tuple[Cell, ...]] = [
            (
                c.feature,
                ", ".join(c.flags),
                *(_pct(c.nan_rate.get(b)) for b in report.batches),
                *(_pct(c.zero_rate.get(b)) for b in report.batches),
            )
            for c in ordered
        ]
        blocks.append(
            ReportTable(
                (
                    "Column",
                    "Flags",
                    *(f"Missing {b}" for b in report.batches),
                    *(f"Zero {b}" for b in report.batches),
                ),
                tuple(rows),
                caption=f"{len(ordered)} of {len(flagged)} flagged columns (most flags first); all of them are in "
                f"{CSV_NAMES['completeness']}.",
            )
        )
    zero_inflated = [c for c in report.completeness if "zero_inflated" in c.flags]
    if zero_inflated:
        top = sorted(zero_inflated, key=lambda c: (-_zero_spread(c), c.feature))[:40]
        blocks.append(
            Figure(
                {
                    "data": [
                        {
                            "type": "heatmap",
                            "x": list(report.batches),
                            "y": [c.feature for c in top],
                            "z": [[c.zero_rate.get(b) for b in report.batches] for c in top],
                            "zmin": 0,
                            "zmax": 1,
                            "colorscale": "Blues",
                            "colorbar": {"title": {"text": "zero rate"}},
                        }
                    ],
                    "layout": {
                        "title": {"text": "Share of exact zeros, zero-inflated columns"},
                        "margin": {"l": 320, "r": 20, "t": 50, "b": 50},
                        "yaxis": {"autorange": "reversed", "tickfont": {"size": 9}},
                        "height": max(300, 18 * len(top) + 100),
                    },
                },
                caption=f"{len(top)} of {len(zero_inflated)} zero-inflated columns, largest difference first.",
            )
        )
    if report.dropped_features:
        reasons: dict[str, list[str]] = {}
        for column, reason in report.dropped_features.items():
            reasons.setdefault(reason, []).append(column)
        blocks.append(Subheading("Dropped before scoring"))
        blocks.append(
            ReportTable(
                ("Reason", "Columns", "Examples"),
                tuple(
                    (reason, len(cols), _listed(cols, 5))
                    for reason, cols in sorted(reasons.items(), key=lambda kv: -len(kv[1]))
                ),
            )
        )
    seg = report.segmentation
    if seg is not None:
        blocks.append(Subheading(f"Segmentation: objects per {seg.unit_column}"))
        blocks.append(
            KeyValues(
                (
                    ("Object count eps2 across batches", seg.count_eps2),
                    ("Count grade", _graded(seg.count_eps2, rubric.eps2)),
                    ("Volume column", seg.volume_column),
                    (
                        "Median volume per batch",
                        ", ".join(f"{b} {format_value(v)}" for b, v in seg.batch_median_volume.items()) or None,
                    ),
                )
            )
        )
        if seg.outliers:
            blocks.append(
                ReportTable(
                    ("Batch", "Unit", "Objects", "Robust z"),
                    tuple((o.batch, o.unit, o.n_objects, o.robust_z) for o in seg.outliers),
                    caption=f"Units whose object count is more than {rubric.unit_count_z:g} robust SDs from the median.",
                )
            )
    return ReportSection(
        "completeness",
        "Data completeness",
        tuple(blocks),
        lead="Missing, zero and constant values: defects to fix upstream before any batch correction.",
    )


def _features_section(report: BatchQCReport) -> ReportSection:
    rubric = report.rubric
    units = {u.feature: u for u in report.units}
    ordered = sorted(report.features, key=lambda f: (-(f.eps2 if f.eps2 is not None else -1.0), f.feature))
    top = ordered[:HTML_TOP_ROWS]
    rows: list[tuple[Cell, ...]] = [
        (
            f.feature,
            f.group,
            f.eps2,
            _graded(f.eps2, rubric.eps2),
            f.rsmd,
            f.ks_max,
            f.log2_median_ratio,
            f.median_shift_mad,
            f.scale_ratio,
            f.multiplicative,
            units[f.feature].omega2 if f.feature in units else None,
            ", ".join(f.flags),
        )
        for f in top
    ]
    blocks: list[Block] = [
        Paragraph(
            f"{len(top)} of {len(report.features)} scored features, largest eps2 first (click a header to sort); "
            f"all of them are in {CSV_NAMES['per_feature']}. eps2 grades: {_bands(rubric.eps2)}."
        ),
        ReportTable(
            (
                "Feature",
                "Group",
                "eps2",
                "Grade",
                "rSMD",
                "Max KS",
                "log2 median ratio",
                "Shift (MADs)",
                "Scale ratio",
                "Gain-like",
                "Unit omega2",
                "Flags",
            ),
            tuple(rows),
        ),
    ]
    pairwise = pairwise_shift_figure(report)
    if pairwise is not None:
        blocks.append(
            Figure(
                pairwise,
                caption="Median over each group's features of |median A - median B| / sqrt((sd A^2 + sd B^2) / 2), "
                "with robust (MAD-scaled) SDs from the QC sample. Shown to locate a shift, not graded.",
            )
        )
    for stat in top[:TOP_FEATURE_BOXES]:
        blocks.append(Figure(feature_box_figure(stat, report.batches), half=True))
    if top:
        blocks.append(
            Paragraph(
                "Boxes are drawn from each batch's median and robust SD, assuming a symmetric distribution: box = "
                f"median +- {_NORMAL_QUARTILE:.3f} SD (a normal's quartiles), whiskers +- {_NORMAL_FENCE:.2f} SD "
                "(Tukey fences). They are not raw quantiles."
            )
        )
    return ReportSection(
        "features",
        "Per-feature batch effects",
        tuple(blocks),
        lead="Effect sizes, never p-values: with thousands of cells every difference is significant.",
    )


def _confounding_badge(cramers_v: float | None, rubric: SeverityRubric) -> Badge:
    if cramers_v is None:
        return Badge("n/a")
    if cramers_v >= rubric.confounding_v_high:
        return Badge("confounded", "bad")
    if cramers_v >= rubric.confounding_v_low:
        return Badge("partly confounded", "warn")
    return Badge("independent", "good")


def _design_section(report: BatchQCReport) -> ReportSection:
    rubric = report.rubric
    design = report.design
    if design is None:
        return ReportSection("design", "Design and confounding", (Paragraph("The design was not assessed."),))
    blocks: list[Block] = [
        KeyValues(
            (
                ("Batch column", design.batch_column),
                ("Bridge units", len(design.bridges)),
                ("Control", f"{design.control_column} = {design.control_label}" if design.control_column else "none"),
                ("Controls in every batch", design.controls_in_every_batch),
                ("Largest Cramer's V (batch vs biology)", design.max_cramers_v),
            )
        ),
        Paragraph(
            "A bridge unit is the same sample (well, control) imaged in two or more batches. Within it only imaging "
            "can differ, so its eps2 separates technical shifts from differences between the samples each batch "
            f"imaged. Confounding: Cramer's V below {rubric.confounding_v_low:g} lets an unbridged shift count as "
            f"likely technical; at or above {rubric.confounding_v_high:g} it is unattributable and no correction is "
            "recommended."
        ),
    ]
    if design.bridges:
        blocks.append(
            ReportTable(
                ("Column", "Unit", "Batches", "Cells per batch"),
                tuple(
                    (b.column, b.label, ", ".join(b.batches), ", ".join(str(n) for n in b.n_cells))
                    for b in design.bridges
                ),
                caption="Bridge units.",
            )
        )
    bridge_rows: list[tuple[Cell, ...]] = [
        (
            g.group,
            s.unit,
            s.batch_a,
            s.batch_b,
            s.n_a,
            s.n_b,
            s.n_features,
            s.eps2_median,
            _graded(s.eps2_median, rubric.eps2),
        )
        for g in report.groups
        for s in g.bridges
    ]
    if bridge_rows:
        blocks.append(
            ReportTable(
                ("Group", "Unit", "Batch A", "Batch B", "Cells A", "Cells B", "Features", "Bridge eps2", "Grade"),
                tuple(bridge_rows),
                caption="Median eps2 over each group's features between the two batches, within the bridge unit.",
            )
        )
    if design.confounding:
        blocks.append(
            ReportTable(
                ("Biology column", "Cramer's V", "Reading", "Levels", "Levels in one batch only"),
                tuple(
                    (
                        c.column,
                        c.cramers_v,
                        _confounding_badge(c.cramers_v, rubric),
                        c.n_levels,
                        _listed(c.confined_levels),
                    )
                    for c in design.confounding
                ),
                caption="Batch against each biology column.",
            )
        )
    if design.batches_without_controls:
        blocks.append(Callout(f"No control cells in: {', '.join(design.batches_without_controls)}.", tone="warn"))
    if design.warnings:
        blocks.append(BulletList(tuple(design.warnings)))
    return ReportSection(
        "design", "Design and confounding", tuple(blocks), lead="What the plate layout lets the analysis conclude."
    )


def _mixing_section(report: BatchQCReport, frame: pd.DataFrame | None, cells_per_batch: int) -> ReportSection:
    rubric = report.rubric
    mixing = _mixing_by_group(report)
    rows: list[tuple[Cell, ...]] = []
    for g in report.groups:
        r2, ilisi, skill = (mixing.get((g.group, m)) for m in ("pca_batch_r2", "ilisi", "classifier_skill"))
        notes = {s.note for s in (r2, ilisi, skill) if s is not None and s.note}
        measured = skill or ilisi or r2
        rows.append(
            (
                g.group,
                r2.value if r2 else None,
                ilisi.value if ilisi else None,
                skill.value if skill else None,
                _graded(skill.value if skill else None, rubric.classifier_skill),
                skill.details.get("balanced_accuracy") if skill else None,
                skill.details.get("chance") if skill else None,
                measured.n_cells if measured else None,
                "; ".join(sorted(notes)),
            )
        )
    blocks: list[Block] = [
        ReportTable(
            (
                "Group",
                "PCA batch R2",
                "iLISI",
                "Classifier skill",
                "Skill grade",
                "Balanced accuracy",
                "Chance",
                "Cells",
                "Note",
            ),
            tuple(rows),
            caption="PCA batch R2: share of the variance of the top PCs explained by batch (reported, not graded; "
            "biology dominates the PCs). iLISI: 0 = every neighbour from the same batch, 1 = batches evenly mixed. "
            "Classifier skill: (balanced accuracy - chance) / (1 - chance) of predicting the batch from the top 10 "
            f"PCs, 0 = chance; grades {_bands(rubric.classifier_skill)}.",
        )
    ]
    if frame is None:
        blocks.append(
            Callout(
                "Views need the cell table: pass frame= to export_report to draw PCA views coloured by batch and "
                "biology.",
                tone="neutral",
            )
        )
    else:
        figures, view_notes = pca_views(report, frame, cells_per_batch=cells_per_batch)
        blocks += figures
        if view_notes:
            blocks.append(BulletList(tuple(view_notes)))
    return ReportSection(
        "mixing",
        "Multivariate batch mixing",
        tuple(blocks),
        lead="Batches can differ along a combination of features that no single feature shows.",
    )


def _classifier_section(report: BatchQCReport, transfer: Mapping[str, Any] | None) -> ReportSection:
    if transfer is None:
        return ReportSection(
            "classifier",
            "Classifier transfer",
            (
                Callout(
                    "Skipped: no leave-one-batch-out result was supplied. It needs annotated cells in at least two "
                    "batches (bfs2.classification.cross_validation.batch_effect_report). The batch classifier in "
                    "Multivariate batch mixing predicts the batch, not a class, and is always measured.",
                    tone="neutral",
                ),
            ),
            lead="How much a cell classifier loses when a whole batch is held out.",
        )
    lopo = transfer.get("leave_one_plate_out") or {}
    random_split = transfer.get("random_split") or {}
    gap = transfer.get("accuracy_gap")
    blocks: list[Block] = [
        KeyValues(
            (
                ("Random-split accuracy", random_split.get("accuracy")),
                ("Leave-one-batch-out accuracy (pooled)", lopo.get("pooled_accuracy")),
                ("Accuracy gap", gap),
                ("Balanced-accuracy gap", transfer.get("balanced_accuracy_gap")),
                (
                    "Reference threshold",
                    f"{DEFAULT_BATCH_EFFECT_THRESHOLD:g} (multi-project training's default for turning per-batch "
                    "normalization on; a default, not a fact)",
                ),
                (
                    "Reading",
                    Badge("gap above threshold", "warn")
                    if gap is not None and gap > DEFAULT_BATCH_EFFECT_THRESHOLD
                    else Badge("gap within threshold", "good")
                    if gap is not None
                    else Badge("n/a"),
                ),
            )
        )
    ]
    per_batch = lopo.get("per_batch") or {}
    if per_batch:
        blocks.append(
            ReportTable(
                ("Held-out batch", "Train rows", "Test rows", "Accuracy", "Balanced accuracy"),
                tuple(
                    (b, r.get("n_train"), r.get("n_test"), r.get("accuracy"), r.get("balanced_accuracy"))
                    for b, r in per_batch.items()
                ),
            )
        )
    skipped = lopo.get("skipped") or {}
    if skipped:
        blocks.append(BulletList(tuple(f"{b} not scored: {reason}" for b, reason in skipped.items())))
    return ReportSection(
        "classifier",
        "Classifier transfer",
        tuple(blocks),
        lead="How much a cell classifier loses when a whole batch is held out.",
    )


def _python_call(rec: Recommendation) -> str | None:
    params = rec.params
    columns = params.get("columns")
    if rec.action_kind != "correct" or not rec.method or not columns:
        return None
    args = [f"    {json.dumps(columns)},", f"    {rec.method!r},", f"    {params.get('batch_column')!r},"]
    if params.get("covariates"):
        args.append(f"    covariates={json.dumps(params['covariates'])},")
    if params.get("control_column"):
        args.append(f"    control_mask=frame[{params['control_column']!r}] == {params.get('control_label')!r},")
    return "\n".join(
        [
            "from bfs2.analytics.batch_qc.corrections import correct",
            "",
            "outcome = correct(",
            "    frame,",
            *args,
            ")",
        ]
    )


def _recommendations_section(report: BatchQCReport) -> ReportSection:
    blocks: list[Block] = []
    if not report.recommendations:
        blocks.append(Paragraph("No recommendation: nothing needs attention under the current rubric."))
    for number, rec in enumerate(report.recommendations, 1):
        params = rec.params
        blocks.append(Subheading(f"{number}. {rec.title}"))
        items: list[tuple[str, Cell]] = [
            ("Action", Badge(rec.action_kind, _ACTION_TONE.get(rec.action_kind, "neutral")))
        ]
        if rec.method:
            items.append(("Transform", rec.method))
        if params.get("columns"):
            items.append(("Columns", f"{len(params['columns'])} ({params.get('group')})"))
        if params.get("excluded_features"):
            items.append(("Left uncorrected", len(params["excluded_features"])))
        if params.get("covariates"):
            items.append(("Protected covariates", ", ".join(params["covariates"])))
        blocks.append(KeyValues(tuple(items)))
        blocks.append(Paragraph(rec.plain_text))
        if rec.cli:
            shell = command_shell_label(rec.cli)  # Windows: PowerShell quoting, which cmd.exe reads differently
            blocks.append(CodeBlock(rec.cli, caption=f"{shell}:" if shell else "Command"))
        call = _python_call(rec)
        if call:
            blocks.append(CodeBlock(call, caption="Python (the exact transform; writes nothing)"))
        if rec.caveats:
            blocks.append(BulletList(tuple(f"Caveat: {c}" for c in rec.caveats)))
    return ReportSection(
        "recommendations",
        "Recommendations",
        tuple(blocks),
        lead="Upstream fixes first: a feature-level correction only hides a processing or design problem.",
    )


def _recommendable(evaluation: Mapping[str, Any]) -> bool:
    """``CorrectionEvaluation.recommendable`` of a serialized evaluation: ran, no harm, residual reduced."""
    return not evaluation.get("error") and not evaluation.get("harms") and bool(evaluation.get("improved"))


def _transition(before: Mapping[str, Any], after: Mapping[str, Any], metric: str) -> str:
    b, a = before.get(metric), after.get(metric)
    if b is None and a is None:
        return "n/a"
    return f"{_num(b)} -> {_num(a)}"


def _corrections_section(report: BatchQCReport) -> ReportSection:
    evaluations = _evaluations(report)
    blocks: list[Block] = []
    if not evaluations:
        blocks.append(
            Paragraph(
                "No correction was evaluated: no group was shifted by imaging, the design was confounded, or the run "
                "used evaluate=False."
            )
        )
    by_group: dict[str, list[dict[str, Any]]] = {}
    for evaluation in evaluations:
        by_group.setdefault(str(evaluation.get("group")), []).append(evaluation)
    for group, members in by_group.items():
        residual = str(members[0].get("residual_metric") or "bridge_residual")
        blocks.append(Subheading(group_label(group)))
        rows: list[tuple[Cell, ...]] = []
        for e in members:
            before, after = e.get("before") or {}, e.get("after") or {}
            rows.append(
                (
                    e.get("rank"),
                    _recommendable(e),
                    e.get("method"),
                    len(e.get("columns") or ()),
                    _transition(before, after, residual),
                    _graded(after.get(residual), report.rubric.eps2),
                    _transition(before, after, "classifier_skill"),
                    _transition(before, after, "ilisi"),
                    _transition(before, after, "biology_eps2"),
                    bool(e.get("resolved")),
                    "; ".join(e.get("harms") or ()),
                    len(e.get("worsened_features") or ()),
                    e.get("error") or "",
                )
            )
        blocks.append(
            ReportTable(
                (
                    "Rank",
                    "Recommendable",
                    "Method",
                    "Features",
                    "Bridge eps2" if residual == "bridge_residual" else "Median eps2",
                    "Grade after",
                    "Classifier skill",
                    "iLISI",
                    "Biology eps2",
                    "Resolved",
                    "Harms",
                    "Features made worse",
                    "Error",
                ),
                tuple(rows),
                caption="Each candidate applied to the QC sample and the group measured again (before -> after). "
                "Rank only orders the candidates (no harm first, then a reduced residual, then the residual and "
                "classifier-skill grades); a candidate with an error is not ranked. A candidate is recommendable "
                "when it made nothing worse and reduced the residual: the recommendation is the best-ranked "
                "recommendable one, and none is recommended when no candidate is.",
            )
        )
        figure = evaluation_figure(group, members)
        if figure is not None:
            blocks.append(Figure(figure))
    if report.corrections:
        blocks.append(Subheading("Applied corrections"))
        blocks.append(
            ReportTable(
                ("Method", "Batch column", "Columns", "Warnings"),
                tuple((c.method, c.batch_column, len(c.columns), "; ".join(c.warnings)) for c in report.corrections),
            )
        )
    tolerances = report.params.get("evaluation_tolerances") or {}
    if tolerances:
        blocks.append(
            Paragraph(
                "A candidate is harmful when classifier skill rises or iLISI falls by more than "
                f"{tolerances.get('mixing')}, or the biology's within-batch eps2 changes by more than "
                f"{_pct(tolerances.get('biology'))}; a feature counts as made worse when its eps2 rises by more than "
                f"{tolerances.get('worsened_eps2_delta')}."
            )
        )
    return ReportSection(
        "corrections",
        "Corrections: before and after",
        tuple(blocks),
        lead="A correction can remove every per-feature shift and still make batches more separable, so each one "
        "is measured again.",
    )


def _band_row(name: str, cuts: tuple[float, float, float], origin: str) -> tuple[Cell, ...]:
    a, b, c = cuts
    return (name, f"< {a:g}", f"{a:g} - {b:g}", f"{b:g} - {c:g}", f">= {c:g}", origin)


def _methods_section(report: BatchQCReport) -> ReportSection:
    rubric = report.rubric
    source = "Cohen 1988 eta-squared conventions, checked on the laser-power set"
    blocks: list[Block] = [
        ReportTable(
            ("Measure", "none", "mild", "moderate", "severe", "Source"),
            (
                _band_row("eps2 (cells, bridge units)", rubric.eps2, source),
                _band_row("unit omega2", rubric.unit_omega2, "BFS2 default"),
                _band_row("batch-classifier skill", rubric.classifier_skill, "BFS2 default"),
            ),
            caption="Each band includes its lower bound.",
            sortable=False,
        ),
        KeyValues(
            (
                ("Confounding: likely technical below Cramer's V", rubric.confounding_v_low),
                ("Confounding: unattributable at or above Cramer's V", rubric.confounding_v_high),
                ("High missing rate", rubric.nan_rate),
                ("Zero-inflation delta", rubric.zero_inflation_delta),
                ("Processing-suspect shift (MADs)", rubric.processing_shift_mad),
                ("Unit count outlier (robust z)", rubric.unit_count_z),
                ("Gain-like: corr(batch medians, batch SDs) above", rubric.multiplicative_corr),
                ("Same acquisition setting within (relative)", rubric.setting_rel_tolerance),
            )
        ),
        Subheading("Definitions"),
        BulletList(
            (
                "eps2: Kruskal-Wallis epsilon-squared H / (n - 1) on a seeded per-batch sample of cells; rank-based, "
                "so robust to outliers and monotone transforms.",
                "Bridge eps2: eps2 between two batches within one bridge unit, median over the group's features; "
                "attribution 'technical-confirmed' when it is at least mild.",
                "rSMD: (largest - smallest batch median) / sqrt(mean of the batches' squared robust SDs); robust SD "
                "= 1.4826 x MAD.",
                "Max KS: largest Kolmogorov-Smirnov distance of a batch against the pooled cells (shape).",
                "log2 median ratio: log2 of the largest over the smallest batch median (a gain shows here).",
                "Unit omega2: (SSB - (k - 1) MSW) / (SST + MSW) on unit (scene/well) medians: batch against "
                "unit-to-unit variation.",
                "iLISI: inverse Simpson index of batch labels among each cell's nearest neighbours in PCA space, "
                "scaled to 0..1.",
                "Classifier skill: (balanced accuracy - 1/B) / (1 - 1/B) of a logistic regression predicting batch "
                "from the top 10 PCs, 5-fold.",
                "Cramer's V: association of batch with a biology column, 0 = independent, 1 = one determines the "
                "other.",
            )
        ),
        Subheading("References"),
        BulletList(_REFERENCES),
    ]
    if report.timings:
        blocks.append(Subheading("Timings"))
        blocks.append(
            ReportTable(("Step", "Seconds"), tuple((k, v) for k, v in report.timings.items()), sortable=False)
        )
    return ReportSection("methods", "Methods and thresholds", tuple(blocks), lead="How every number was computed.")


def report_sections(
    report: BatchQCReport,
    *,
    frame: pd.DataFrame | None = None,
    classifier_transfer: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    view_cells_per_batch: int = 1000,
) -> list[ReportSection]:
    """The HTML report's sections, in order (provenance is appended by the renderer)."""
    return [
        _summary_section(report),
        _inventory_section(report, provenance or {}),
        _completeness_section(report),
        _features_section(report),
        _design_section(report),
        _mixing_section(report, frame, view_cells_per_batch),
        _classifier_section(report, classifier_transfer),
        _recommendations_section(report),
        _corrections_section(report),
        _methods_section(report),
    ]


def report_title(report: BatchQCReport) -> str:
    return f"Batch QC: {len(report.batches)} batches by {report.batch_column}"


def render_report_html(
    report: BatchQCReport,
    *,
    frame: pd.DataFrame | None = None,
    classifier_transfer: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    title: str | None = None,
    view_cells_per_batch: int = 1000,
) -> str:
    """The self-contained HTML report as text."""
    provenance = provenance if provenance is not None else report_provenance(report, hash_inputs="none")
    sections = report_sections(
        report,
        frame=frame,
        classifier_transfer=classifier_transfer,
        provenance=provenance,
        view_cells_per_batch=view_cells_per_batch,
    )
    return _document(report, sections, provenance, title)


def _document(
    report: BatchQCReport, sections: Sequence[ReportSection], provenance: Mapping[str, Any], title: str | None
) -> str:
    subtitle = f"Overall: {report.overall_grade}" + (f" ({report.overall_group})" if report.overall_group else "")
    return render_document(
        title or report_title(report),
        sections,
        subtitle=subtitle,
        provenance=provenance,
        generated_at=provenance.get("generated_at"),
    )


# ---------------------------------------------------------------------------- markdown


def recommendations_markdown(report: BatchQCReport) -> str:
    """The recommendations as Markdown: verdict, then each rule with its command and caveats."""
    lines = [
        f"# {report_title(report)}",
        "",
        f"Overall: **{report.overall_grade}**" + (f" ({report.overall_group})" if report.overall_group else ""),
        "",
        report.overall_reason or "No feature group could be graded.",
        "",
        _rubric_sentence(report.rubric),
        "",
    ]
    if not report.recommendations:
        lines += ["No recommendation: nothing needs attention under the current rubric.", ""]
    for number, rec in enumerate(report.recommendations, 1):
        lines += [
            f"## {number}. {rec.title}",
            "",
            f"Action: {rec.action_kind}" + (f" | Transform: {rec.method}" if rec.method else ""),
            "",
            rec.plain_text,
            "",
        ]
        if rec.cli:
            shell = command_shell_label(rec.cli)
            lines += [*([f"{shell}:"] if shell else []), "```", rec.cli, "```", ""]
        if rec.caveats:
            lines += [f"- {c}" for c in rec.caveats] + [""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- writers


def _write_csv(frame: pd.DataFrame, path: Path) -> Path:
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def _figures(sections: Iterable[ReportSection]) -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    for section in sections:
        index = 0
        for block in section.blocks:
            if isinstance(block, Figure):
                index += 1
                found.append((f"{len(found) + 1:02d}_{section.id}_{index}", block.figure))
    return found


def _write_pngs(figures: Sequence[tuple[str, Any]], directory: Path) -> dict[str, Path]:
    import importlib.util

    if importlib.util.find_spec("kaleido") is None:
        raise RuntimeError("kaleido is not installed (pip install 'bfs2[analytics]'); the HTML has every figure.")
    import plotly.io as pio

    directory.mkdir()
    written: dict[str, Path] = {}
    for name, figure in figures:
        path = directory / f"{name}.png"
        pio.write_image(figure, str(path), format="png")
        written[f"png:{name}"] = path
    return written


def export_report(
    report: BatchQCReport,
    out_dir: str | Path,
    formats: Sequence[str] = DEFAULT_FORMATS,
    *,
    frame: pd.DataFrame | None = None,
    inputs: Sequence[InputFile | str | Path] = (),
    classifier_transfer: Mapping[str, Any] | None = None,
    title: str | None = None,
    hash_inputs: str = "fast",
    view_cells_per_batch: int = 1000,
) -> ExportedReport:
    """Write the report directory ``out_dir`` (see the module docstring for the files).

    Args:
        report: A report from :func:`~bfs2.analytics.batch_qc.engine.run_batch_qc`
            (or read back with :func:`load_report`).
        out_dir: The report directory; it must not exist yet or be empty
            (:func:`default_report_dir` gives a timestamped one). Nothing is
            overwritten.
        formats: Any of ``html``, ``json``, ``csv``, ``md``, ``png``. ``json``
            also writes ``provenance.json``. ``png`` needs kaleido and Chrome;
            when they cannot render, the reason is in ``skipped`` and the rest
            is written.
        frame: The cell table the report was computed from, for the PCA views;
            without it the views are left out with a note.
        inputs: The feature tables read, as
            :class:`~bfs2.analytics.batch_qc.corrections.InputFile` records
            (taken when read) or paths, for the provenance.
        classifier_transfer: The dict from
            :func:`bfs2.classification.cross_validation.batch_effect_report`, when
            annotations exist in two or more batches.
        title: HTML title; default "Batch QC: <n> batches by <column>".
        hash_inputs: ``fast`` | ``full`` | ``none`` (see :func:`report_provenance`).
        view_cells_per_batch: Cells per batch drawn in each PCA view.

    Raises:
        ValueError: unknown or no formats, or an unknown ``hash_inputs``.
        FileExistsError: ``out_dir`` exists and is not an empty directory, or
            another export is writing it.
    """
    requested = list(dict.fromkeys(formats))
    unknown = [f for f in requested if f not in REPORT_FORMATS]
    if unknown or not requested:
        raise ValueError(
            f"Unknown report format(s) {unknown}. Choose any of: {', '.join(REPORT_FORMATS)}."
            if unknown
            else f"No report format requested. Choose any of: {', '.join(REPORT_FORMATS)}."
        )
    as_literal(hash_inputs, HASH_MODES, field="hash_inputs")
    target = Path(out_dir)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(
            f"{target} already exists and is not an empty directory; reports are never overwritten. Choose a new "
            "directory, e.g. default_report_dir(<workspace home>)."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.mkdir()
        created = True
    except FileExistsError:
        created = False  # an empty directory given by the caller; the claim below decides whose it is
    # Two exports can both pass the check above (same second-resolution name): only the one holding the
    # claim writes, so a failing export never removes the other's report, and one that finished in
    # between is found by the second look.
    claim = target / _CLAIM_NAME
    try:
        claim.open("xb").close()
    except FileExistsError:
        raise FileExistsError(
            f"Another export is writing {target}; reports are never overwritten. Choose a new directory."
        ) from None
    if any(child != claim for child in target.iterdir()):
        claim.unlink()
        raise FileExistsError(
            f"Another export wrote {target} meanwhile; reports are never overwritten. Choose a new directory."
        )

    files: dict[str, Path] = {}
    skipped: dict[str, str] = {}
    try:
        provenance = report_provenance(report, inputs=inputs, hash_inputs=hash_inputs)
        if "json" in requested:
            text = json.dumps(report.to_dict(), indent=1, allow_nan=False, ensure_ascii=False)
            files["json"] = write_document(target / REPORT_JSON, text + "\n")
            text = json.dumps(_jsonable(provenance), indent=2, allow_nan=False, ensure_ascii=False)
            files["provenance"] = write_document(target / PROVENANCE_JSON, text + "\n")
        if "csv" in requested:
            tables = {
                "per_feature": per_feature_table(report),
                "groups": groups_table(report),
                "completeness": completeness_table(report),
                "corrections": corrections_table(report),
            }
            for key, table in tables.items():
                files[key] = _write_csv(table, target / CSV_NAMES[key])
        if "md" in requested:
            files["recommendations"] = write_document(target / RECOMMENDATIONS_MD, recommendations_markdown(report))
        if "html" in requested or "png" in requested:
            sections = report_sections(
                report,
                frame=frame,
                classifier_transfer=classifier_transfer,
                provenance=provenance,
                view_cells_per_batch=view_cells_per_batch,
            )
            if "html" in requested:
                files["html"] = write_document(target / REPORT_HTML, _document(report, sections, provenance, title))
            if "png" in requested:
                try:
                    files.update(_write_pngs(_figures(sections), target / FIGURES_DIR))
                except (ImportError, RuntimeError, ValueError, OSError) as exc:  # kaleido or Chrome missing/failing
                    skipped["png"] = f"{type(exc).__name__}: {exc}"
                    logger.warning(f"Batch-QC report: PNG figures skipped ({skipped['png']})")
    except BaseException:
        if created:
            shutil.rmtree(target, ignore_errors=True)
        else:
            for child in target.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
        raise
    claim.unlink()
    logger.info(f"Wrote batch-QC report {target} ({', '.join(sorted(files))})")
    return ExportedReport(directory=target, files=files, skipped=skipped)


def load_report(path: str | Path) -> BatchQCReport:
    """Read a report back from ``report.json`` (or the report directory holding it)."""
    source = Path(path)
    if source.is_dir():
        source = source / REPORT_JSON
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} does not exist. Pass a report.json written by export_report, or its report directory."
        )
    return BatchQCReport.from_dict(json.loads(source.read_text(encoding="utf-8")))


def zip_report(report_dir: str | Path, zip_path: str | Path | None = None) -> Path:
    """Zip a report directory for download; default ``<report_dir>.zip`` beside it. Never overwrites."""
    source = Path(report_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"{source} is not a directory. Pass the directory export_report wrote.")
    target = Path(zip_path) if zip_path is not None else source.parent / f"{source.name}.zip"
    if target.resolve().is_relative_to(source.resolve()):
        raise ValueError(f"The archive {target} would be inside the directory it zips ({source}). Put it beside it.")
    if target.exists():
        raise FileExistsError(f"{target} already exists; archives are never overwritten. Choose another name.")
    created = False  # an archive another caller created after the check above is theirs: never remove it
    try:
        with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            created = True
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    archive.write(path, f"{source.name}/{path.relative_to(source).as_posix()}")
    except BaseException:
        if created:
            target.unlink(missing_ok=True)
        raise
    return target


__all__ = [
    "CSV_NAMES",
    "DEFAULT_FORMATS",
    "HASH_MODES",
    "PROVENANCE_JSON",
    "RECOMMENDATIONS_MD",
    "REPORTS_DIR_NAME",
    "REPORT_FORMATS",
    "REPORT_HTML",
    "REPORT_JSON",
    "ExportedReport",
    "biology_column",
    "completeness_table",
    "corrections_table",
    "default_report_dir",
    "evaluation_figure",
    "export_report",
    "feature_box_figure",
    "group_eps2_figure",
    "groups_table",
    "load_report",
    "pairwise_shift_figure",
    "pca_views",
    "per_feature_table",
    "recommendations_markdown",
    "render_report_html",
    "report_provenance",
    "report_sections",
    "report_title",
    "zip_report",
]
