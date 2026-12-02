"""
Figure export helpers for the interactive Data Viewer (F11).

Writes the current chart out as either a standalone interactive HTML document
(always available, and offline-safe by default) or a static PNG/SVG image
(requires the optional ``kaleido`` backend, and for kaleido 1.x Google Chrome).
Both accept either a Plotly :class:`~plotly.graph_objects.Figure` or a plain
figure ``dict`` (Dash callbacks hand figures around as dicts), and write into a
caller-chosen directory, creating it as needed.

Public API (kept small on purpose; the viewer callbacks and the assistant's
renderer both call it):

- :func:`default_export_dir` -- ``<project_root>/visualizations/exports/``.
- :func:`export_basename` -- a filesystem-safe file stem naming the project,
  scene, chart, feature and time.
- :func:`export_figure_html` -- self-contained HTML (plotly.js inline).
- :func:`export_figure_image` -- PNG/SVG; raises :class:`FigureExportUnavailable`
  with the fix when kaleido or Chrome is missing. Callers catch it and show its
  message; HTML export is the fallback that always works.
- :func:`require_kaleido` and :func:`unavailable_message` -- the same checks for a
  caller that renders through kaleido itself (the assistant's renderer), so both
  paths raise one exception type with one message.

Plotly/kaleido are imported lazily inside each function so importing this module
never pulls in the optional ``analytics`` extra.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "EXPORT_BASENAME_MAX_LEN",
    "FigureExportUnavailable",
    "default_export_dir",
    "export_basename",
    "export_figure_html",
    "export_figure_image",
    "require_kaleido",
    "unavailable_message",
]

#: Longest stem :func:`export_basename` returns. Leaves room for the extension and
#: a deep ``<project_root>/visualizations/exports/`` inside Windows' 260-char path limit.
EXPORT_BASENAME_MAX_LEN = 120

_HTML_FALLBACK = "HTML export works without it."


class FigureExportUnavailable(RuntimeError):
    """Static image export cannot run in this environment; the message says how to fix it.

    Raised by :func:`export_figure_image` when kaleido is not installed, is too
    old for the installed plotly, or (kaleido 1.x) finds no Google Chrome to
    render with. It never signals a bad figure: genuine render errors propagate
    unchanged. Subclasses :class:`RuntimeError`, so existing broad handlers still
    catch it.
    """


def default_export_dir(project_root: str | Path) -> Path:
    """Return the conventional export directory for a project.

    The Data Viewer writes exported figures under
    ``<project_root>/visualizations/exports/``. The directory is *not* created
    here; the export functions create whatever ``out_dir`` they are given.
    """
    return Path(project_root) / "visualizations" / "exports"


def _safe_basename(basename: str) -> str:
    """Reduce ``basename`` to a single safe filename component.

    Rejects empty, absolute, and traversal-bearing names so an exported file
    can never escape its ``out_dir`` (e.g. ``"../etc/passwd"`` or
    ``"/etc/passwd"``). Returns the bare filename component.
    """
    name = Path(basename).name
    if not name or name in (".", ".."):
        raise ValueError(
            f"Invalid export basename {basename!r}. Provide a non-empty filename "
            "with no path separators or traversal components."
        )
    return name


def _name_token(value: object) -> str:
    """ASCII letters and digits; every other run of characters becomes one ``-``.

    Same convention as ``lineage_qc._sanitize_token``, restricted to ASCII so a
    token can never carry a separator, ``..``, a drive colon, a space or a
    character a download header cannot encode. ``_`` is reserved as the token
    separator.
    """
    return re.sub(r"[^A-Za-z0-9]+", "-", str(value)).strip("-")


def _fit_tokens(tokens: list[str], shrinkable: set[int], max_len: int) -> list[str]:
    """Trim the longest shrinkable token one character at a time until ``"_".join`` fits."""
    out = list(tokens)
    while len("_".join(out)) > max_len:
        candidates = [i for i in shrinkable if len(out[i]) > 1]
        if not candidates:
            break
        longest = max(candidates, key=lambda i: (len(out[i]), i))
        out[longest] = out[longest][:-1].rstrip("-") or out[longest][0]
    return out


def export_basename(
    kind: str,
    *,
    project: str | Path | None = None,
    scene: str | None = None,
    chart_type: str | None = None,
    feature: str | None = None,
    ts: datetime | str | None = None,
) -> str:
    """Return a filesystem-safe export file stem (no extension).

    Layout: ``bfs_<kind>_<project>_<scene>_<chart_type>_<feature>_<ts>``, e.g.
    ``bfs_chart_lattice-proj_S0_box_Volume-um-3_20261112_120648``. Missing or
    blank tokens are dropped. ``project`` may be a project root path; only its
    last component is used, on either separator. ``ts`` is a datetime, an
    already-formatted string, or ``None`` for now (``YYYYmmdd_HHMMSS``).

    Every token is reduced to ASCII letters, digits and ``-`` (``_`` only ever
    separates tokens), so the result is one filename component on every OS.
    It is at most :data:`EXPORT_BASENAME_MAX_LEN` characters: the longest of
    project/scene/chart/feature/kind is shortened first, and the ``bfs`` prefix
    and the timestamp that keeps names unique are never cut.

    Raises ``ValueError`` when ``kind`` has no letters or digits.
    """
    kind_token = _name_token(kind)
    if not kind_token:
        raise ValueError(
            f"export_basename needs a kind with letters or digits (e.g. 'chart', 'outliers'); got {kind!r}."
        )
    if isinstance(ts, datetime):
        ts_token = ts.strftime("%Y%m%d_%H%M%S")
    elif ts is None:
        ts_token = datetime.now().strftime("%Y%m%d_%H%M%S")
    else:
        ts_token = re.sub(r"[^A-Za-z0-9_]+", "-", ts).strip("-_")[:32]
    project_name = None
    if project is not None:
        project_name = str(project).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]

    tokens = ["bfs", kind_token]
    shrinkable = {1}
    for value in (project_name, scene, chart_type, feature):
        token = _name_token(value) if value is not None else ""
        if token:
            shrinkable.add(len(tokens))
            tokens.append(token)
    if ts_token:
        tokens.append(ts_token)
    return "_".join(_fit_tokens(tokens, shrinkable, EXPORT_BASENAME_MAX_LEN))


def _to_figure(fig_dict_or_figure: Any) -> Any:
    """Coerce a Plotly figure or a plain figure ``dict`` into a Figure.

    Plotly is imported lazily so the module import stays free of the optional
    ``analytics`` extra.
    """
    import plotly.graph_objects as go

    if isinstance(fig_dict_or_figure, go.Figure):
        return fig_dict_or_figure
    return go.Figure(fig_dict_or_figure)


def export_figure_html(
    fig_dict_or_figure: Any,
    out_dir: str | Path,
    basename: str,
    *,
    plotlyjs: Literal["inline", "cdn"] = "inline",
) -> Path:
    """Write a figure to a standalone interactive HTML file and return its path.

    Parameters
    ----------
    fig_dict_or_figure :
        A Plotly :class:`~plotly.graph_objects.Figure` or a figure ``dict``.
    out_dir :
        Destination directory; created (with parents) if it does not exist.
    basename :
        File stem (without extension); ``.html`` is appended.
    plotlyjs :
        ``"inline"`` (default) embeds the plotly.js bundle, so the file renders
        offline and from any folder; it adds ~4.8 MB (plotly.js 3.x). ``"cdn"``
        loads plotly.js from cdn.plot.ly instead (~8 KB file, blank offline).

    The document is complete (``full_html=True``), so it opens directly in a
    browser and prints to PDF from there.
    """
    if plotlyjs not in ("inline", "cdn"):
        raise ValueError(f"Unsupported plotlyjs mode {plotlyjs!r}. Use 'inline' (offline-safe) or 'cdn'.")
    name = _safe_basename(basename)
    fig = _to_figure(fig_dict_or_figure)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.html"
    html = fig.to_html(include_plotlyjs=True if plotlyjs == "inline" else "cdn", full_html=True)
    path.write_text(html, encoding="utf-8")
    return path


def _dist_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _first_line(exc: BaseException) -> str:
    lines = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {lines[0][:200]}" if lines else type(exc).__name__


def unavailable_message(exc: BaseException, fmt: str) -> str | None:
    """The actionable message for a kaleido render failure caused by the environment, else None.

    plotly 6.1+ turns choreographer's ``ChromeNotFoundError`` into a plain
    ``RuntimeError`` ("Kaleido requires Google Chrome", naming ``plotly_get_chrome``),
    and raises another ``RuntimeError`` (naming the "Kaleido package") when kaleido
    is older than 1.0. A Chrome that was found but would not start, or closed while
    rendering, raises choreographer's ``BrowserFailedError``/``BrowserClosedError``.
    ``fmt`` (e.g. ``"PNG"``) opens the message. Any other error returns ``None``.
    """
    chain: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    failed = next(
        (e for e in chain if {cls.__name__ for cls in type(e).__mro__} & {"BrowserFailedError", "BrowserClosedError"}),
        None,
    )
    if failed is not None:
        return (
            f"{fmt} export found Chrome, but it failed to start or closed while rendering ({_first_line(failed)}). "
            "Check that Chrome opens on this machine, or set the BROWSER_PATH environment variable to a working "
            f"chrome executable. {_HTML_FALLBACK}"
        )
    text = str(exc)
    if (
        "plotly_get_chrome" in text
        or "requires Google Chrome" in text
        or any(type(e).__name__ == "ChromeNotFoundError" for e in chain)
    ):
        browser_path = os.environ.get("BROWSER_PATH")
        where = f" (BROWSER_PATH={browser_path!r} points at no browser)" if browser_path else ""
        return (
            f"{fmt} export needs Google Chrome: kaleido {_dist_version('kaleido')} renders images "
            f"through Chrome and found none{where}. Install Chrome, or run plotly_get_chrome in this "
            f"environment to download a copy for plotly. {_HTML_FALLBACK}"
        )
    if "kaleido package" in text.lower():
        plotly_version = _dist_version("plotly")
        if plotly_version.split(".")[0] in {"4", "5"}:
            # plotly 5 raises a ValueError naming "the kaleido package" when kaleido 1.x
            # (which dropped the scope API plotly 5 imports) is installed.
            return (
                f"{fmt} export cannot use kaleido {_dist_version('kaleido')} with plotly {plotly_version}: "
                'kaleido 1.x needs plotly 6.1 or newer. Upgrade it with: pip install --upgrade "plotly>=6.1" '
                f"(kaleido 1.x also needs Google Chrome). {_HTML_FALLBACK}"
            )
        return (
            f"{fmt} export needs kaleido>=1 with plotly {_dist_version('plotly')}, but kaleido "
            f'{_dist_version("kaleido")} is installed. Upgrade it with: pip install --upgrade "kaleido>=1" '
            f"(kaleido 1.x also needs Google Chrome). {_HTML_FALLBACK}"
        )
    return None


def require_kaleido(fmt: str) -> None:
    """Raise :class:`FigureExportUnavailable` with the install command when kaleido cannot be imported.

    ``fmt`` (e.g. ``"PNG"``) opens the message.
    """
    try:
        import kaleido  # noqa: F401  (presence check only)
    except ImportError as exc:
        raise FigureExportUnavailable(
            f"{fmt} export needs the optional 'kaleido' package, which is not installed in this "
            "environment. Install it with: pip install kaleido (kaleido 1.x also needs Google Chrome; run "
            f"plotly_get_chrome afterwards if Chrome is not installed). {_HTML_FALLBACK}"
        ) from exc


def export_figure_image(fig_dict_or_figure: Any, out_dir: str | Path, basename: str, fmt: str = "png") -> Path:
    """Write a static image (PNG/SVG) via Plotly + kaleido; return its path.

    ``fmt`` is one of ``"png"`` or ``"svg"`` (``ValueError`` otherwise).

    Raises :class:`FigureExportUnavailable` when the environment cannot render
    images -- kaleido missing (``pip install kaleido``), too old for plotly,
    kaleido 1.x without Google Chrome (``plotly_get_chrome``), or a Chrome that
    would not start -- with that fix in its message. Nothing is written in that
    case. Other errors propagate.
    """
    fmt = fmt.lower().lstrip(".")
    if fmt not in ("png", "svg"):
        raise ValueError(f"Unsupported image format {fmt!r}. Use 'png' or 'svg'.")

    require_kaleido(fmt.upper())
    name = _safe_basename(basename)
    fig = _to_figure(fig_dict_or_figure)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.{fmt}"
    try:
        fig.write_image(str(path), format=fmt)
    except (RuntimeError, ValueError) as exc:
        message = unavailable_message(exc, fmt.upper())
        if message is None:
            raise
        raise FigureExportUnavailable(message) from exc
    return path
