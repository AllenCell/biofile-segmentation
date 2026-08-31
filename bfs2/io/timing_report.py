"""Render an HTML report with plots from measured timelapse timing profiles.

The plots are inline SVG built here rather than by matplotlib or plotly, so the
report renders in CI and on a microscope workstation alike -- neither library is
a hard dependency of BFS2, and a report that needs one would be unavailable
exactly where the acquisition data lives. The output is a single self-contained
file that opens in any browser.
"""

from __future__ import annotations

import html
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .timelapse_timing import StackTiming, TimelapseTimingProfile

ROW_COLUMNS = (
    "file",
    "format",
    "source",
    "scene",
    "timepoint",
    "start_s",
    "interval_s",
    "stack_duration_s",
    "nominal_interval_s",
)
"""Columns ``profile_rows`` writes, and the ones ``profiles_from_rows`` reads back."""

_FORMAT_COLORS = {"ND2": "#2a6fb5", "CZI": "#d1651b"}
_DEFAULT_COLOR = "#6b7280"

_Trace = tuple[str, list[tuple[int, float]]]
"""One file's normalised interval trace: its format, and (timepoint, value) points."""

# Beyond this many traces the drift plot is a solid block of ink and the file is
# tens of MB; the report says outright when it has sampled rather than drawn all.
MAX_TRACES = 200


@dataclass
class FileSummary:
    """One profiled scene, reduced to the numbers the report compares across files."""

    file: str
    file_format: str
    source: str
    scene: int
    num_timepoints: int
    nominal_interval_s: float | None
    median_interval_s: float | None
    first_interval_s: float | None
    last_interval_s: float | None
    drift_s_per_timepoint: float | None
    median_stack_duration_s: float | None
    total_elapsed_h: float

    @property
    def overrun_fraction(self) -> float | None:
        """Measured median divided by nominal, minus one; ``None`` without both."""
        if self.nominal_interval_s is None or self.nominal_interval_s <= 0:
            return None
        if self.median_interval_s is None:
            return None
        return self.median_interval_s / self.nominal_interval_s - 1.0


def summarize_profile(profile: TimelapseTimingProfile) -> FileSummary:
    """Reduce one timing profile to its comparable summary numbers."""
    intervals = profile.intervals_s
    durations = profile.durations_s
    return FileSummary(
        file=Path(profile.path).name,
        file_format=Path(profile.path).suffix.lstrip(".").upper(),
        source=profile.source,
        scene=profile.scene,
        num_timepoints=len(profile.stacks),
        nominal_interval_s=profile.nominal_interval_s,
        median_interval_s=float(np.median(intervals)) if len(intervals) else None,
        first_interval_s=float(intervals[0]) if len(intervals) else None,
        last_interval_s=float(intervals[-1]) if len(intervals) else None,
        drift_s_per_timepoint=profile.drift_s_per_timepoint,
        # All-zero durations mean one stamp per stack, not instantaneous stacks.
        median_stack_duration_s=float(np.median(durations)) if len(durations) and durations.any() else None,
        total_elapsed_h=profile.total_elapsed_s / 3600.0,
    )


def looks_like_timing_rows(fieldnames: Sequence[str] | None) -> bool:
    """True when a CSV header is ``profile_rows`` output rather than a file list.

    A file list names files; only saved timing rows carry per-timepoint columns,
    so the two are never ambiguous.
    """
    if not fieldnames:
        return False
    present = {str(name).strip() for name in fieldnames}
    return {"file", "timepoint", "start_s"}.issubset(present)


def _read_float(value: object) -> float | None:
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


@dataclass
class _Group:
    """Rows of one saved profile, accumulated while reading a rows CSV."""

    file_format: str
    source: str
    nominal_interval_s: float | None
    stacks: list[StackTiming]


def profiles_from_rows(rows: Iterable[Mapping[str, object]]) -> list[TimelapseTimingProfile]:
    """Rebuild profiles from saved ``profile_rows`` output.

    Lets a report be re-rendered from an existing ``--output-csv`` without
    re-reading the files, which over a share or S3 is the whole cost of the run.
    Only the fields the rows carry are restored: scene, channel and Z counts are
    not among them and come back as 0.
    """
    grouped: dict[tuple[str, int], _Group] = {}
    for row in rows:
        name = str(row.get("file", "")).strip()
        start_s = _read_float(row.get("start_s"))
        timepoint = _read_float(row.get("timepoint"))
        if not name or start_s is None or timepoint is None:
            continue
        scene = int(_read_float(row.get("scene")) or 0)
        group = grouped.setdefault(
            (name, scene),
            _Group(
                file_format=str(row.get("format", "")).strip(),
                source=str(row.get("source", "")).strip(),
                nominal_interval_s=_read_float(row.get("nominal_interval_s")),
                stacks=[],
            ),
        )
        group.stacks.append(
            StackTiming(
                timepoint=int(timepoint),
                start_s=start_s,
                duration_s=_read_float(row.get("stack_duration_s")) or 0.0,
                interval_s=_read_float(row.get("interval_s")),
            )
        )

    profiles = []
    for (name, scene), group in grouped.items():
        stacks = sorted(group.stacks, key=lambda stack: stack.timepoint)
        suffix = group.file_format.lower()
        # The rows carry the file's name, not its path; restore the suffix from
        # the format column so the report can colour ND2 apart from CZI.
        path = name if not suffix or name.lower().endswith(f".{suffix}") else f"{name}.{suffix}"
        profiles.append(
            TimelapseTimingProfile(
                path=path,
                scene=scene,
                num_timepoints=len(stacks),
                num_scenes=0,
                num_channels=0,
                num_z=0,
                nominal_interval_s=group.nominal_interval_s,
                stacks=stacks,
                source=group.source,
            )
        )
    return profiles


_PLOT_W = 780
_PLOT_H = 340
_PAD_LEFT = 82
_PAD_RIGHT = 20
_PAD_TOP = 18
_PAD_BOTTOM = 54


@dataclass
class _Axis:
    """A value range mapped onto one pixel span, linearly or by decade."""

    lo: float
    hi: float
    log: bool = False

    def __post_init__(self) -> None:
        if self.log:
            # A log axis cannot show zero or negative values; callers filter them
            # out first, and this only guards a range that collapsed to a point.
            self.lo = max(self.lo, 1e-9)
            self.hi = max(self.hi, self.lo * 10)
        elif self.hi <= self.lo:
            pad = abs(self.lo) * 0.5 or 1.0
            self.lo, self.hi = self.lo - pad, self.hi + pad

    def unit(self, value: float) -> float:
        """Position of ``value`` in the range, 0 at ``lo`` and 1 at ``hi``."""
        if self.log:
            lo, hi, v = math.log10(self.lo), math.log10(self.hi), math.log10(max(value, 1e-9))
        else:
            lo, hi, v = self.lo, self.hi, value
        return (v - lo) / (hi - lo)

    def ticks(self) -> list[float]:
        if self.log:
            # log_first/log_last: integer EXPONENTS, unlike the linear
            # branch's `first`, which is a float tick value.
            log_first = math.floor(math.log10(self.lo))
            log_last = math.ceil(math.log10(self.hi))
            return [10.0**e for e in range(log_first, log_last + 1) if self.lo <= 10.0**e <= self.hi]
        span = self.hi - self.lo
        step = 10.0 ** math.floor(math.log10(span / 5)) if span > 0 else 1.0
        for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
            if span / (step * mult) <= 6:
                step *= mult
                break
        first = math.ceil(self.lo / step) * step
        out: list[float] = []
        value = first
        while value <= self.hi + step * 1e-9:
            out.append(value)
            value += step
        return out


def _fmt_tick(value: float) -> str:
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1e5 or magnitude < 1e-2:
        return f"{value:.0e}".replace("e+0", "e").replace("e-0", "e-")
    if magnitude >= 100:
        return f"{value:,.0f}"
    if magnitude >= 1:
        return f"{value:g}"
    return f"{value:.2f}"


def _chart(title: str, x_axis: _Axis, y_axis: _Axis, x_label: str, y_label: str, marks: str) -> str:
    """Frame, gridlines and axis labels around pre-positioned ``marks`` SVG."""
    x0, x1 = _PAD_LEFT, _PLOT_W - _PAD_RIGHT
    y0, y1 = _PLOT_H - _PAD_BOTTOM, _PAD_TOP
    parts = [
        f'<svg class="chart" viewBox="0 0 {_PLOT_W} {_PLOT_H}" role="img" aria-label="{html.escape(title)}">',
        f'<rect x="{x0}" y="{y1}" width="{x1 - x0}" height="{y0 - y1}" fill="#fbfbfd" stroke="#d5d8dd"/>',
    ]
    for tick in y_axis.ticks():
        y = y0 + (y1 - y0) * y_axis.unit(tick)
        parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e6e8ec"/>')
        parts.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end" class="tick">{_fmt_tick(tick)}</text>')
    for tick in x_axis.ticks():
        x = x0 + (x1 - x0) * x_axis.unit(tick)
        parts.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y1}" stroke="#e6e8ec"/>')
        parts.append(f'<text x="{x:.1f}" y="{y0 + 20}" text-anchor="middle" class="tick">{_fmt_tick(tick)}</text>')
    parts.append(marks)
    parts.append(
        f'<text x="{(x0 + x1) / 2:.0f}" y="{_PLOT_H - 12}" text-anchor="middle" class="axis">{html.escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="16" y="{(y0 + y1) / 2:.0f}" text-anchor="middle" class="axis" '
        f'transform="rotate(-90 16 {(y0 + y1) / 2:.0f})">{html.escape(y_label)}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def _place(x_axis: _Axis, y_axis: _Axis):
    """Return functions mapping data values to pixel coordinates in the frame."""
    x0, x1 = _PAD_LEFT, _PLOT_W - _PAD_RIGHT
    y0, y1 = _PLOT_H - _PAD_BOTTOM, _PAD_TOP
    return (
        lambda v: x0 + (x1 - x0) * min(max(x_axis.unit(v), 0.0), 1.0),
        lambda v: y0 + (y1 - y0) * min(max(y_axis.unit(v), 0.0), 1.0),
    )


def _color_for(file_format: str) -> str:
    return _FORMAT_COLORS.get(file_format.upper(), _DEFAULT_COLOR)


def _sample_evenly(items: Sequence[_Trace]) -> tuple[list[_Trace], str]:
    """Up to ``MAX_TRACES`` items, evenly spread, plus a note when it sampled."""
    if len(items) <= MAX_TRACES:
        return list(items), ""
    step = len(items) / MAX_TRACES
    picked = [items[int(i * step)] for i in range(MAX_TRACES)]
    return picked, f"Showing {MAX_TRACES} of {len(items)} traces, evenly sampled across the cohort."


def interval_trace_chart(profiles: Sequence[TimelapseTimingProfile]) -> tuple[str, str]:
    """Interval over time, each file normalised by its own median.

    Normalising is what makes the cohort comparable: files configured at 5 s and
    at 30 min share one axis, and a flat line at 1.0 is an acquisition that kept
    its period regardless of what that period was.
    """
    traces: list[tuple[str, list[tuple[int, float]]]] = []
    for profile in profiles:
        points = [(s.timepoint, s.interval_s) for s in profile.stacks if s.interval_s is not None]
        if len(points) < 2:
            continue
        median = float(np.median([value for _, value in points]))
        if median <= 0:
            continue
        fmt = Path(profile.path).suffix.lstrip(".").upper()
        traces.append((fmt, [(timepoint, value / median) for timepoint, value in points]))
    if not traces:
        return "", "No file has two measured intervals to plot."

    keep, note = _sample_evenly(traces)
    all_y = np.array([y for _, points in keep for _, y in points], dtype=np.float64)
    max_x = max(timepoint for _, points in keep for timepoint, _ in points)
    # Clip the axis at the 99.5th percentile: a single stalled timepoint is
    # often 50x the median and would flatten every other trace onto the floor.
    y_hi = float(np.percentile(all_y, 99.5)) * 1.05
    x_axis = _Axis(0, float(max_x))
    y_axis = _Axis(0.0, max(y_hi, 1.2))
    px, py = _place(x_axis, y_axis)

    marks = [
        f'<line x1="{px(0)}" y1="{py(1.0)}" x2="{px(max_x)}" y2="{py(1.0)}" stroke="#111827" stroke-dasharray="4 3"/>'
    ]
    for fmt, points in keep:
        path = " ".join(
            f"{'M' if index == 0 else 'L'}{px(timepoint):.1f},{py(y):.1f}"
            for index, (timepoint, y) in enumerate(points)
        )
        marks.append(f'<path d="{path}" fill="none" stroke="{_color_for(fmt)}" stroke-width="1" opacity="0.35"/>')
    clipped = int((all_y > y_axis.hi).sum())
    if clipped:
        note = (note + " " if note else "") + f"{clipped} point(s) above {y_axis.hi:.1f}x are drawn at the top edge."
    return _chart(
        "Interval over time",
        x_axis,
        y_axis,
        "timepoint",
        "interval / that file's median",
        "".join(marks),
    ), note


def drift_histogram(summaries: Sequence[FileSummary]) -> tuple[str, str]:
    """Distribution of per-file interval drift, in seconds gained per timepoint."""
    values = [
        (s.file_format.upper(), s.drift_s_per_timepoint) for s in summaries if s.drift_s_per_timepoint is not None
    ]
    if not values:
        return "", "No file has enough timepoints to fit a drift slope."

    drifts = np.array([v for _, v in values], dtype=np.float64)
    lo = float(np.percentile(drifts, 1))
    hi = float(np.percentile(drifts, 99))
    if hi <= lo:
        lo, hi = float(drifts.min()) - 0.5, float(drifts.max()) + 0.5
    edges = np.linspace(lo, hi, 25)
    formats = sorted({f for f, _ in values})
    counts = {f: np.histogram([v for g, v in values if g == f], bins=edges)[0] for f in formats}
    tallest = max(int(c.max()) for c in counts.values())

    x_axis = _Axis(float(edges[0]), float(edges[-1]))
    y_axis = _Axis(0.0, float(tallest) * 1.1)
    px, py = _place(x_axis, y_axis)
    slot = (px(edges[1]) - px(edges[0])) / max(len(formats), 1)
    marks = (
        [f'<line x1="{px(0)}" y1="{py(0)}" x2="{px(0)}" y2="{py(y_axis.hi)}" stroke="#111827" stroke-dasharray="4 3"/>']
        if lo <= 0 <= hi
        else []
    )
    for index, fmt in enumerate(formats):
        for bin_index, count in enumerate(counts[fmt]):
            if count <= 0:
                continue
            x = px(float(edges[bin_index])) + slot * index
            marks.append(
                f'<rect x="{x:.1f}" y="{py(float(count)):.1f}" width="{max(slot - 0.5, 0.8):.1f}" '
                f'height="{py(0) - py(float(count)):.1f}" fill="{_color_for(fmt)}" opacity="0.8"/>'
            )
    outside = int(((drifts < lo) | (drifts > hi)).sum())
    note = f"{outside} file(s) outside the plotted range are not drawn; they are in the table below." if outside else ""
    return _chart(
        "Drift distribution",
        x_axis,
        y_axis,
        "interval drift (seconds gained per timepoint)",
        "files",
        "".join(marks),
    ), note


def measured_vs_nominal_chart(summaries: Sequence[FileSummary]) -> tuple[str, str]:
    """Measured median interval against the interval the metadata declares."""
    points = [
        (s.file_format.upper(), s.nominal_interval_s, s.median_interval_s)
        for s in summaries
        if s.nominal_interval_s and s.nominal_interval_s > 0 and s.median_interval_s and s.median_interval_s > 0
    ]
    missing = len(summaries) - len(points)
    if not points:
        return "", "No file declares a usable nominal interval to compare against."

    lo = min(min(n, m) for _, n, m in points) * 0.7
    hi = max(max(n, m) for _, n, m in points) * 1.4
    axis = _Axis(lo, hi, log=True)
    px, py = _place(axis, axis)
    marks = [f'<line x1="{px(lo)}" y1="{py(lo)}" x2="{px(hi)}" y2="{py(hi)}" stroke="#111827" stroke-dasharray="4 3"/>']
    for fmt, nominal, measured in points:
        marks.append(
            f'<circle cx="{px(nominal):.1f}" cy="{py(measured):.1f}" r="3.5" fill="{_color_for(fmt)}" opacity="0.65"/>'
        )
    note = f"{missing} file(s) declare no usable nominal interval and are not plotted." if missing else ""
    return _chart(
        "Measured vs declared",
        axis,
        axis,
        "nominal interval from metadata (s)",
        "measured median interval (s)",
        "".join(marks),
    ), note


GROWTH_THRESHOLD = 0.10
"""Fraction by which the last interval must exceed the first to count as growing."""


def cohort_stats(summaries: Sequence[FileSummary]) -> dict[str, object]:
    """Headline numbers for one format's files: overrun, drift, and how many grew."""
    overruns = [s.overrun_fraction for s in summaries if s.overrun_fraction is not None]
    drifts = [s.drift_s_per_timepoint for s in summaries if s.drift_s_per_timepoint is not None]
    growing = [
        s
        for s in summaries
        if s.first_interval_s
        and s.last_interval_s
        and s.first_interval_s > 0
        and s.last_interval_s > s.first_interval_s * (1 + GROWTH_THRESHOLD)
    ]
    return {
        "files": len(summaries),
        "timepoints": sum(s.num_timepoints for s in summaries),
        "median_overrun": float(np.median(overruns)) if overruns else None,
        "overrun_files": len(overruns),
        "median_drift_s_per_tp": float(np.median(drifts)) if drifts else None,
        "drift_files": len(drifts),
        "growing": len(growing),
        "worst": max(summaries, key=lambda s: s.drift_s_per_timepoint or -math.inf) if drifts else None,
    }


def _fmt_seconds(value: float | None) -> str:
    if value is None:
        return "&mdash;"
    if abs(value) >= 600:
        return f"{value / 60:,.1f} min"
    return f"{value:,.2f} s"


def _fmt_pct(value: float | None) -> str:
    return "&mdash;" if value is None else f"{value:+.1%}"


def _summary_table(summaries: Sequence[FileSummary]) -> str:
    rows = sorted(summaries, key=lambda s: s.drift_s_per_timepoint or -math.inf, reverse=True)
    cells = []
    for s in rows:
        cells.append(
            "<tr>"
            f'<td class="name">{html.escape(s.file)}</td>'
            f"<td>{html.escape(s.file_format)}</td>"
            f"<td>{s.scene}</td>"
            f"<td>{s.num_timepoints}</td>"
            f"<td>{_fmt_seconds(s.nominal_interval_s)}</td>"
            f"<td>{_fmt_seconds(s.median_interval_s)}</td>"
            f"<td>{_fmt_pct(s.overrun_fraction)}</td>"
            f"<td>{'&mdash;' if s.drift_s_per_timepoint is None else f'{s.drift_s_per_timepoint:+.3f}'}</td>"
            f"<td>{_fmt_seconds(s.first_interval_s)}</td>"
            f"<td>{_fmt_seconds(s.last_interval_s)}</td>"
            f"<td>{_fmt_seconds(s.median_stack_duration_s)}</td>"
            f"<td>{s.total_elapsed_h:,.2f} h</td>"
            "</tr>"
        )
    header = (
        "<tr><th>file</th><th>format</th><th>scene</th><th>T</th><th>nominal</th><th>measured median</th>"
        "<th>vs nominal</th><th>drift s/tp</th><th>first</th><th>last</th><th>stack</th><th>elapsed</th></tr>"
    )
    return f"<table><thead>{header}</thead><tbody>{''.join(cells)}</tbody></table>"


_STYLE = """
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:0;padding:32px;
color:#1f2328;background:#fff;line-height:1.5}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 8px}
.sub{color:#57606a;font-size:13px;margin:0 0 24px}
.cards{display:flex;flex-wrap:wrap;gap:12px}
.card{border:1px solid #d5d8dd;border-radius:8px;padding:12px 16px;min-width:190px}
.card .k{font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:#57606a}
.card .v{font-size:20px;font-weight:600}
.card .d{font-size:12px;color:#57606a}
.chart{width:100%;max-width:780px;height:auto}
.tick{font-size:11px;fill:#57606a}.axis{font-size:12px;fill:#1f2328}
.note{font-size:12px;color:#8a5a00;margin:4px 0 0}
.legend{font-size:12px;color:#57606a;margin:4px 0 0}
.legend span{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 12px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:12px;width:100%}
th,td{border-bottom:1px solid #e6e8ec;padding:5px 10px;text-align:right;white-space:nowrap}
th{text-align:right;color:#57606a;font-weight:600}
td.name,th:first-child{text-align:left}
"""


def _cards(stats: Mapping[str, object], file_format: str) -> str:
    worst = stats["worst"]
    worst_text = "&mdash;"
    if isinstance(worst, FileSummary) and worst.drift_s_per_timepoint is not None:
        worst_text = f"{worst.drift_s_per_timepoint:+.3f} s/tp &middot; {html.escape(worst.file)}"
    median_drift = stats["median_drift_s_per_tp"]
    return "".join(
        [
            '<div class="cards">',
            f'<div class="card"><div class="k">{html.escape(file_format)} files</div>'
            f'<div class="v">{stats["files"]}</div><div class="d">{stats["timepoints"]:,} timepoints</div></div>',
            f'<div class="card"><div class="k">median vs nominal</div>'
            f'<div class="v">{_fmt_pct(stats["median_overrun"])}</div>'  # type: ignore[arg-type]
            f'<div class="d">over {stats["overrun_files"]} file(s) declaring one</div></div>',
            f'<div class="card"><div class="k">median drift</div>'
            f'<div class="v">{"&mdash;" if median_drift is None else f"{median_drift:+.3f} s/tp"}</div>'
            f'<div class="d">over {stats["drift_files"]} file(s)</div></div>',
            f'<div class="card"><div class="k">intervals that grew</div>'
            f'<div class="v">{stats["growing"]} / {stats["files"]}</div>'
            f'<div class="d">last &gt; first by {GROWTH_THRESHOLD:.0%}</div></div>',
            f'<div class="card"><div class="k">steepest drift</div>'
            f'<div class="v" style="font-size:14px">{worst_text}</div></div>',
            "</div>",
        ]
    )


def render_report_html(profiles: Sequence[TimelapseTimingProfile], title: str = "Timelapse interval profile") -> str:
    """Assemble the standalone HTML report from measured timing profiles."""
    summaries = [summarize_profile(p) for p in profiles]
    formats = sorted({s.file_format.upper() for s in summaries})

    parts = [
        f"<title>{html.escape(title)}</title>",
        f"<style>{_STYLE}</style>",
        f"<h1>{html.escape(title)}</h1>",
        '<p class="sub">Measured from the acquisition times the microscope recorded per frame, '
        "compared against the interval the file metadata declares &mdash; which is only what the "
        "acquisition was <em>configured</em> with.</p>",
    ]
    if not summaries:
        parts.append("<p>No timing profiles to report.</p>")
        return "\n".join(parts)

    for file_format in formats:
        subset = [s for s in summaries if s.file_format.upper() == file_format]
        parts.append(_cards(cohort_stats(subset), file_format))

    legend = (
        '<p class="legend">'
        + "".join(f'<span style="background:{_color_for(f)}"></span>{html.escape(f)}' for f in formats)
        + "</p>"
    )

    for heading, (svg, note) in [
        ("Interval over time", interval_trace_chart(profiles)),
        ("How much each file drifts", drift_histogram(summaries)),
        ("Measured median vs declared interval", measured_vs_nominal_chart(summaries)),
    ]:
        parts.append(f"<h2>{html.escape(heading)}</h2>")
        parts.append(svg if svg else f'<p class="note">{html.escape(note)}</p>')
        if svg:
            parts.append(legend)
            if note:
                parts.append(f'<p class="note">{html.escape(note)}</p>')

    parts.append("<h2>Per file</h2>")
    parts.append(f'<div class="scroll">{_summary_table(summaries)}</div>')
    return "\n".join(parts)


def write_report_html(
    profiles: Sequence[TimelapseTimingProfile], path: Path, title: str = "Timelapse interval profile"
) -> Path:
    """Write the report to ``path`` and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report_html(profiles, title=title), encoding="utf-8")
    return path
