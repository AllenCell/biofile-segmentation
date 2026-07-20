"""Lineage / tracking quality-control analyzers + a Claude-pasteable export.

The BFS Data Viewer's lineage tree can surface two classes of likely tracking
errors that the user wants to export and feed to Claude (to tune tracking
loss-function weights or the phenotype-splitting step):

1. **Continuation-as-new-track** — a parent with EXACTLY ONE child is not a real
   division; it is almost always a track-id relabel where one biological track
   was split across several ids (it renders as a straight line, and a run of them
   shows "multiple parents in a line"). :func:`find_continuation_links` finds each
   single-child link and :func:`collapse_continuation_chains` joins runs of them.

2. **Volume-conservation violations** — with a 5-min frame interval, at a genuine
   division the two daughter volumes (at their first timepoint) should sum to
   within ``low``..``high`` (default 0.85x..1.15x) of the parent's volume at its
   last (pre-division) timepoint. :func:`find_conservation_violations` flags the
   divisions outside that band.

The analyzers are PURE (graph + volume/time-span dicts in, dataclasses out) so
they are unit-testable without Dash or DuckDB. :func:`build_lineage_qc_report` /
:func:`write_lineage_qc_report` assemble + write a JSON + markdown + CSV report.

The report additionally embeds, when supplied by the impure callback layer, the
per-instance diagnostics from ``track_diagnostics`` (plan §5.1), the tracking
cost-function configuration snapshot, and a provenance block (scene + classifier
version + reproducibility: git commit/branch/dirty, config hash, bfs2 version).
This module stays PURE: git info and the config hash are *passed in* (gathered in
the impure IO/callback layer), never computed here.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from .lineage import _reverse_graph

if TYPE_CHECKING:
    from .track_diagnostics import InstanceDiagnostics, TrackingConfigSnapshot

__all__ = [
    "DEFAULT_CONS_HIGH",
    "DEFAULT_CONS_LOW",
    "DEFAULT_INTERVAL_MIN",
    "ConservationViolation",
    "ContinuationChain",
    "ContinuationLink",
    "build_lineage_qc_report",
    "collapse_continuation_chains",
    "find_conservation_violations",
    "find_continuation_links",
    "write_lineage_qc_report",
]

# Failure-mode legend (§6): mode -> one-line "what tripped → knob to tune". Kept
# here (not in the pure-core classifier) because it is markdown-presentation only.
FAILURE_MODE_LEGEND: dict[str, str] = {
    "merge_undersegmentation": "volume spike + a previous neighbor lost → raise `track_size_weight`, check segmentation merge",
    "split_oversegmentation": "sharp volume drop + a new short-lived nearby track → check `min_overlap_fraction`, mitosis thresholds",
    "continuation_relabel": "single-child relabel (often a frame gap) → search radius too small / enable gap closing (`track_max_gap_length`)",
    "volume_conservation_violation": "(D1+D2)/parent off-band → division miscalled / mitosis volume gates",
    "weak_link_high_cost": "reconstructed cost near `cost_threshold` → tune the dominant term's weight",
    "ambiguous_candidates": "≥2 candidates with a near-tie alternative cost → search radius too large or `dist_weight` too low",
    "gate_violation": "displacement / |Δz| near a hard gate → loosen `track_max_jump_factor` / `track_max_z_step`",
    "none": "no heuristic tripped",
}

DEFAULT_CONS_LOW = 0.85
DEFAULT_CONS_HIGH = 1.15
DEFAULT_INTERVAL_MIN = 5.0


@dataclass
class ContinuationLink:
    """A single-child parent->child link (a likely track-id relabel)."""

    parent_track_id: int
    child_track_id: int
    parent_t_end: int | None = None
    child_t_start: int | None = None
    gap_frames: int | None = None
    parent_volume: float | None = None
    child_volume: float | None = None
    volume_ratio: float | None = None


@dataclass
class ContinuationChain:
    """A maximal run of continuation links — one biological track split across ids."""

    track_ids: list[int]
    n_links: int
    t_start: int | None = None
    t_end: int | None = None


@dataclass
class ConservationViolation:
    """A division whose daughter-sum/parent volume ratio is outside the band."""

    parent_track_id: int
    daughter_track_ids: list[int]
    daughter_first_volumes: list[float | None]
    parent_predivision_volume: float | None
    ratio: float
    division_timepoint: int | None = None
    direction: str = "high"  # "low" or "high"


def _spans(time_spans):
    return {int(k): (int(v[0]), int(v[1])) for k, v in (time_spans or {}).items()}


def find_continuation_links(
    graph: dict[int, list[int]],
    time_spans: dict[int, tuple[int, int]] | None = None,
    first_volumes: dict[int, float] | None = None,
    last_volumes: dict[int, float] | None = None,
) -> list[ContinuationLink]:
    """Return every single-child parent->child link (likely a track-id relabel)."""
    children, _roots, _nodes = _reverse_graph(graph)
    spans = _spans(time_spans)
    first_volumes = first_volumes or {}
    last_volumes = last_volumes or {}

    links: list[ContinuationLink] = []
    for parent in sorted(children):
        kids = children[parent]
        if len(kids) != 1:  # 0 = leaf, >=2 = genuine division
            continue
        child = int(kids[0])
        p_end = spans[parent][1] if parent in spans else None
        c_start = spans[child][0] if child in spans else None
        gap = (c_start - p_end) if (p_end is not None and c_start is not None) else None
        p_vol = last_volumes.get(parent)
        c_vol = first_volumes.get(child)
        ratio = (float(c_vol) / float(p_vol)) if (p_vol and c_vol and float(p_vol) > 0) else None
        links.append(
            ContinuationLink(
                parent_track_id=int(parent),
                child_track_id=child,
                parent_t_end=p_end,
                child_t_start=c_start,
                gap_frames=gap,
                parent_volume=float(p_vol) if p_vol is not None else None,
                child_volume=float(c_vol) if c_vol is not None else None,
                volume_ratio=ratio,
            )
        )
    return links


def collapse_continuation_chains(links: list[ContinuationLink]) -> list[ContinuationChain]:
    """Join consecutive continuation links into chains (one track split across ids)."""
    nxt = {link.parent_track_id: link.child_track_id for link in links}
    by_parent = {link.parent_track_id: link for link in links}
    mid_children = set(nxt.values())  # ids that are a continuation child of some link

    chains: list[ContinuationChain] = []
    for start in sorted(nxt):
        if start in mid_children:
            continue  # not a chain HEAD (it continues an earlier link)
        ids = [start]
        seen = {start}
        cur = start
        while cur in nxt:
            nxt_id = nxt[cur]
            if nxt_id in seen:  # cycle guard
                break
            ids.append(nxt_id)
            seen.add(nxt_id)
            cur = nxt_id
        if len(ids) < 2:
            continue
        head_link = by_parent.get(ids[0])
        tail_link = by_parent.get(ids[-2])
        chains.append(
            ContinuationChain(
                track_ids=ids,
                n_links=len(ids) - 1,
                t_start=head_link.parent_t_end if head_link else None,
                t_end=tail_link.child_t_start if tail_link else None,
            )
        )
    return chains


def find_conservation_violations(
    conservation: dict[int, float],
    graph: dict[int, list[int]] | None = None,
    first_volumes: dict[int, float] | None = None,
    last_volumes: dict[int, float] | None = None,
    time_spans: dict[int, tuple[int, int]] | None = None,
    low: float = DEFAULT_CONS_LOW,
    high: float = DEFAULT_CONS_HIGH,
) -> list[ConservationViolation]:
    """Flag divisions whose (D1+D2)/parent volume ratio is outside ``[low, high]``."""
    children = _reverse_graph(graph)[0] if graph else {}
    spans = _spans(time_spans)
    first_volumes = first_volumes or {}
    last_volumes = last_volumes or {}

    out: list[ConservationViolation] = []
    for parent, ratio in sorted(conservation.items()):
        ratio = float(ratio)
        if low <= ratio <= high:
            continue
        p = int(parent)
        daughters = sorted(int(d) for d in children.get(p, []))
        out.append(
            ConservationViolation(
                parent_track_id=p,
                daughter_track_ids=daughters,
                daughter_first_volumes=[first_volumes.get(d) for d in daughters],
                parent_predivision_volume=last_volumes.get(p),
                ratio=ratio,
                division_timepoint=spans[p][1] if p in spans else None,
                direction="low" if ratio < low else "high",
            )
        )
    return out


def build_lineage_qc_report(
    scene: str,
    continuation_links: list[ContinuationLink],
    continuation_chains: list[ContinuationChain],
    conservation_violations: list[ConservationViolation],
    *,
    low: float = DEFAULT_CONS_LOW,
    high: float = DEFAULT_CONS_HIGH,
    interval_min: float = DEFAULT_INTERVAL_MIN,
    generated_at: str | None = None,
    config_snapshot: TrackingConfigSnapshot | None = None,
    instance_diagnostics: list[InstanceDiagnostics] | None = None,
    classifier: dict | None = None,
    reproducibility: dict | None = None,
) -> dict:
    """Assemble a JSON-serializable QC report dict.

    The continuation / conservation analyzers are the original payload. When the
    impure callback layer also supplies them, this embeds:

    - ``tracking_config`` — :class:`~bfs2.analytics.track_diagnostics.TrackingConfigSnapshot`
      (the cost-function weights + gates + frame interval that drove the run),
    - ``instance_diagnostics`` — the per-(track, timepoint)
      :class:`~bfs2.analytics.track_diagnostics.InstanceDiagnostics` list,
    - ``failure_mode_summary`` — counts per failure mode across those instances,
    - ``provenance`` — a self-identifying block with ``scene``, the ``classifier``
      dict, the ``reproducibility`` dict (git + config_hash + bfs2 version),
      ``generated_at``, ``frame_interval_min``, ``conservation_bounds``, and the
      ``tracking_config``.

    **Stays PURE**: ``classifier`` and ``reproducibility`` (git commit/branch and
    the config hash) are gathered in the impure IO/callback layer and passed in —
    never computed here.
    """
    generated = generated_at or datetime.now().isoformat(timespec="seconds")
    diags = instance_diagnostics or []
    tracking_config = asdict(config_snapshot) if config_snapshot is not None else None

    report: dict = {
        "scene": scene,
        "generated_at": generated,
        "frame_interval_min": interval_min,
        "conservation_bounds": {"low": low, "high": high},
        "tracking_config": tracking_config,
        "provenance": {
            "scene": scene,
            "classifier": classifier,
            "reproducibility": reproducibility,
            "generated_at": generated,
            "frame_interval_min": interval_min,
            "conservation_bounds": {"low": low, "high": high},
            "tracking_config": tracking_config,
        },
        "summary": {
            "continuation_links": len(continuation_links),
            "continuation_chains": len(continuation_chains),
            "conservation_violations": len(conservation_violations),
            "instance_diagnostics": len(diags),
        },
        "failure_mode_summary": dict(Counter(d.failure_mode for d in diags)),
        "continuation_links": [asdict(c) for c in continuation_links],
        "continuation_chains": [asdict(c) for c in continuation_chains],
        "conservation_violations": [asdict(v) for v in conservation_violations],
        "instance_diagnostics": [asdict(d) for d in diags],
    }
    return report


def _sanitize_token(value: str | None, fallback: str) -> str:
    """Lower-noise filename token: keep alnum, collapse everything else to ``-``."""
    text = str(value) if value is not None else ""
    token = "".join(ch if ch.isalnum() else "-" for ch in text).strip("-")
    return token or fallback


def _classifier_token(report: dict) -> str:
    """The classifier-version token for the filename (``noclf`` when no predictions)."""
    clf = (report.get("provenance") or {}).get("classifier")
    name = clf.get("predictions_name") if isinstance(clf, dict) else None
    return _sanitize_token(name, "noclf")


def _safe_stem(scene: str, classifier: str, generated_at: str) -> str:
    """``lineage_qc_{scene}_{classifier}_{generated_at}`` with each token sanitized."""
    sc = _sanitize_token(scene, "all")
    clf = _sanitize_token(classifier, "noclf")
    ts = _sanitize_token(generated_at, "report")
    return f"lineage_qc_{sc}_{clf}_{ts}"


def _provenance_line(report: dict) -> str:
    """One-line ``git {commit[:8]}[-dirty] (branch) · config_hash {hash[:8]}`` for the markdown."""
    repro = (report.get("provenance") or {}).get("reproducibility") or {}
    git = repro.get("git") or {}
    commit = git.get("commit")
    parts: list[str] = []
    if commit:
        tag = f"git {str(commit)[:8]}"
        if git.get("dirty"):
            tag += "-dirty"
        branch = git.get("branch")
        if branch:
            tag += f" ({branch})"
        parts.append(tag)
    config_hash = repro.get("config_hash")
    if config_hash:
        parts.append(f"config_hash {str(config_hash)[:8]}")
    version = repro.get("bfs2_version")
    if version:
        parts.append(f"bfs2 {version}")
    return " · ".join(parts) if parts else "—"


def _g(x: object) -> str:
    """Format a numeric value compactly, or ``—`` when ``None``."""
    if x is None:
        return "—"
    try:
        return f"{float(x):g}"
    except (TypeError, ValueError):
        return str(x)


def _markdown_report(report: dict) -> str:
    s = report["summary"]
    lo = report["conservation_bounds"]["low"]
    hi = report["conservation_bounds"]["high"]
    prov = report.get("provenance") or {}
    clf = prov.get("classifier") or {}
    classifier_name = clf.get("predictions_name") if isinstance(clf, dict) else None
    lines = [
        "# Lineage / tracking QC report",
        "",
        "Paste this into Claude to troubleshoot tracking — e.g. tuning the tracking "
        "loss-function weights or the phenotype-splitting step.",
        "",
        f"- Scene: `{report['scene']}`",
        f"- Classifier: `{classifier_name or 'noclf'}`",
        f"- Provenance: {_provenance_line(report)}",
        f"- Generated: {report['generated_at']}",
        f"- Frame interval: {report['frame_interval_min']} min",
        f"- Volume-conservation band: {lo}x – {hi}x of the parent's pre-division volume",
        "",
        "## Summary",
        f"- Continuation links (single-child relabels): {s['continuation_links']}",
        f"- Continuation chains (one track split across ids): {s['continuation_chains']}",
        f"- Volume-conservation violations: {s['conservation_violations']}",
        f"- Per-instance diagnostics: {s.get('instance_diagnostics', 0)}",
    ]

    cfg = report.get("tracking_config")
    if cfg:
        lines += [
            "",
            "## Tracking cost-function configuration",
            "| parameter | value |",
            "| --- | --- |",
            f"| search_radius ({cfg.get('search_radius_source', 'config')}) | {_g(cfg.get('search_radius'))} |",
            f"| dist_weight | {_g(cfg.get('dist_weight'))} |",
            f"| size_weight | {_g(cfg.get('size_weight'))} |",
            f"| motion_weight | {_g(cfg.get('motion_weight'))} |",
            f"| cost_threshold | {_g(cfg.get('cost_threshold'))} |",
            f"| min_overlap_fraction | {_g(cfg.get('min_overlap_fraction'))} |",
            f"| max_jump_factor | {_g(cfg.get('max_jump_factor'))} |",
            f"| max_z_step | {_g(cfg.get('max_z_step'))} |",
            f"| z_scale | {_g(cfg.get('z_scale'))} |",
            f"| frame_interval_min | {_g(cfg.get('frame_interval_min'))} |",
            f"| mitosis_cost_threshold | {_g(cfg.get('mitosis_cost_threshold'))} |",
            f"| daughter_max_distance_factor | {_g(cfg.get('daughter_max_distance_factor'))} |",
            f"| daughter_volume_ratio_max | {_g(cfg.get('daughter_volume_ratio_max'))} |",
        ]

    lines += [
        "",
        "## Continuation chains (likely track-id relabels)",
        "| track ids (parent→…→child) | links | t_start | t_end |",
        "| --- | --- | --- | --- |",
    ]
    for c in report["continuation_chains"]:
        ids = " → ".join(str(t) for t in c["track_ids"])
        lines.append(f"| {ids} | {c['n_links']} | {c['t_start']} | {c['t_end']} |")
    lines += [
        "",
        "## Volume-conservation violations",
        "| parent | daughters | parent vol (pre-div) | daughter first vols | ratio | dir | t |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for v in report["conservation_violations"]:
        ds = ", ".join(str(t) for t in v["daughter_track_ids"])
        dv = ", ".join(f"{x:g}" if x is not None else "—" for x in v["daughter_first_volumes"])
        pv = f"{v['parent_predivision_volume']:g}" if v["parent_predivision_volume"] is not None else "—"
        lines.append(
            f"| {v['parent_track_id']} | {ds} | {pv} | {dv} | {v['ratio']:g} | {v['direction']} | {v['division_timepoint']} |"
        )

    diags = report.get("instance_diagnostics") or []
    flagged = [d for d in diags if d.get("failure_mode", "none") != "none"]
    fm_summary = report.get("failure_mode_summary") or {}
    lines += [
        "",
        "## Per-instance diagnostics (flagged)",
    ]
    if flagged:
        lines += [
            "| track | t | class | prob | velocity | IoU (src) | n_cand | total cost | dominant | failure mode |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for d in flagged:
            cost = d.get("cost") or {}
            iou = d.get("iou_with_prev")
            iou_cell = f"{iou:g} ({d.get('iou_source', '—')})" if iou is not None else f"— ({d.get('iou_source', '—')})"
            lines.append(
                f"| {d.get('track_id')} | {d.get('timepoint')} | {d.get('predicted_class') or '—'} "
                f"| {_g(d.get('class_probability'))} | {_g(d.get('velocity'))} | {iou_cell} "
                f"| {d.get('n_candidates', 0)} | {_g(cost.get('total_cost'))} "
                f"| {cost.get('dominant_term') or '—'} | `{d.get('failure_mode')}` |"
            )
    else:
        lines.append("_No instances tripped a failure-mode heuristic._")

    lines += [
        "",
        "## Failure-mode legend (what tripped → knob to tune)",
        "| mode | count | what it means / knob to tune |",
        "| --- | --- | --- |",
    ]
    seen_modes = list(fm_summary) + [m for m in FAILURE_MODE_LEGEND if m not in fm_summary]
    for mode in seen_modes:
        count = fm_summary.get(mode, 0)
        lines.append(f"| `{mode}` | {count} | {FAILURE_MODE_LEGEND.get(mode, '—')} |")

    return "\n".join(lines) + "\n"


def _csv_rows(report: dict) -> list[dict]:
    rows: list[dict] = []
    for c in report["continuation_chains"]:
        rows.append(
            {
                "kind": "continuation_chain",
                "track_ids": " ".join(str(t) for t in c["track_ids"]),
                "n_links": c["n_links"],
                "t_start": c["t_start"],
                "t_end": c["t_end"],
                "ratio": "",
                "direction": "",
            }
        )
    for v in report["conservation_violations"]:
        rows.append(
            {
                "kind": "conservation_violation",
                "track_ids": " ".join(str(t) for t in [v["parent_track_id"], *v["daughter_track_ids"]]),
                "n_links": "",
                "t_start": v["division_timepoint"],
                "t_end": "",
                "ratio": v["ratio"],
                "direction": v["direction"],
            }
        )
    return rows


# Wide per-instance CSV columns (one row per (track_id, timepoint)). The `scene`
# + `classifier_run` columns are stamped on every row so the flat table stays
# self-describing once detached from the report (plan §5.4 / §5.10).
_INSTANCE_CSV_FIELDS = [
    "scene",
    "classifier_run",
    "track_id",
    "timepoint",
    "object_id",
    "predicted_class",
    "class_probability",
    "centroid_x",
    "centroid_y",
    "centroid_z",
    "displacement",
    "velocity",
    "prev_track_id",
    "iou_with_prev",
    "iou_source",
    "candidate_track_ids",
    "candidate_object_ids",
    "n_candidates",
    "best_alt_cost",
    "search_radius_used",
    "distance_term",
    "iou_term",
    "size_term",
    "motion_term",
    "total_cost",
    "dominant_term",
    "failure_mode",
    "failure_reason",
]


def _write_instance_diagnostics_csv(report: dict, path: str | Path) -> Path:
    """Write the wide per-instance diagnostics table (one row per ``(track, t)``).

    Every row is stamped with ``scene`` + ``classifier_run`` so the flat CSV is
    the LLM-joinable, self-describing artifact even after it is detached from the
    JSON/markdown report. List columns (candidate ids) are space-joined; the cost
    terms are flattened out of the nested ``cost`` block.
    """
    path = Path(path)
    scene = report.get("scene", "all")
    classifier_run = _classifier_token(report)
    diags = report.get("instance_diagnostics") or []

    rows: list[dict] = []
    for d in diags:
        cost = d.get("cost") or {}
        rows.append(
            {
                "scene": scene,
                "classifier_run": classifier_run,
                "track_id": d.get("track_id"),
                "timepoint": d.get("timepoint"),
                "object_id": d.get("object_id"),
                "predicted_class": d.get("predicted_class"),
                "class_probability": d.get("class_probability"),
                "centroid_x": d.get("centroid_x"),
                "centroid_y": d.get("centroid_y"),
                "centroid_z": d.get("centroid_z"),
                "displacement": d.get("displacement"),
                "velocity": d.get("velocity"),
                "prev_track_id": d.get("prev_track_id"),
                "iou_with_prev": d.get("iou_with_prev"),
                "iou_source": d.get("iou_source"),
                "candidate_track_ids": " ".join(str(t) for t in (d.get("candidate_track_ids") or [])),
                "candidate_object_ids": " ".join(
                    str(t) for t in (d.get("candidate_object_ids") or []) if t is not None
                ),
                "n_candidates": d.get("n_candidates", 0),
                "best_alt_cost": d.get("best_alt_cost"),
                "search_radius_used": d.get("search_radius_used"),
                "distance_term": cost.get("distance_term"),
                "iou_term": cost.get("iou_term"),
                "size_term": cost.get("size_term"),
                "motion_term": cost.get("motion_term"),
                "total_cost": cost.get("total_cost"),
                "dominant_term": cost.get("dominant_term"),
                "failure_mode": d.get("failure_mode"),
                "failure_reason": d.get("failure_reason"),
            }
        )

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_INSTANCE_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_lineage_qc_report(report: dict, out_dir: str | Path, *, svg: str | None = None) -> list[Path]:
    """Write the report under ``out_dir`` and return every path written.

    Always writes ``.json`` + ``.md`` + ``.csv`` (the legacy summary CSV) +
    ``_instances.csv`` (the wide per-instance table). When ``svg`` is supplied
    (the labeled lineage tree from the analytics SVG renderer) it is also written
    as ``.svg``. Every artifact shares the
    ``lineage_qc_{scene}_{classifier}_{generated_at}`` stem so scene + classifier
    version are visible in the file list itself.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(
        report.get("scene", "all"),
        _classifier_token(report),
        report.get("generated_at", "report"),
    )

    json_path = out / f"{stem}.json"
    md_path = out / f"{stem}.md"
    csv_path = out / f"{stem}.csv"
    instances_path = out / f"{stem}_instances.csv"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_markdown_report(report), encoding="utf-8")

    rows = _csv_rows(report)
    fields = ["kind", "track_ids", "n_links", "t_start", "t_end", "ratio", "direction"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    _write_instance_diagnostics_csv(report, instances_path)

    paths = [json_path, md_path, csv_path, instances_path]
    if svg is not None:
        svg_path = out / f"{stem}.svg"
        svg_path.write_text(svg, encoding="utf-8")
        paths.append(svg_path)

    return paths
