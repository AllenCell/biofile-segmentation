"""
Figure export helpers for the interactive Data Viewer (F11).

Writes the current chart out as either a standalone interactive HTML document
(always available) or a static PNG/SVG image (requires the optional ``kaleido``
backend). Both accept either a Plotly :class:`~plotly.graph_objects.Figure` or
a plain figure ``dict`` (Dash callbacks hand figures around as dicts), and write
into a caller-chosen directory, creating it as needed.

Default output location convention: ``<project_root>/visualizations/exports/``
(see :func:`default_export_dir`).

Plotly/kaleido are imported lazily inside each function so importing this module
never pulls in the optional ``analytics`` extra. ``export_figure_image`` returns
``None`` (rather than raising) when ``kaleido`` is missing so the caller can
surface a clear message and otherwise degrade gracefully.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = [
    "default_export_dir",
    "export_figure_html",
    "export_figure_image",
]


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


def _to_figure(fig_dict_or_figure: Any) -> Any:
    """Coerce a Plotly figure or a plain figure ``dict`` into a Figure.

    Plotly is imported lazily so the module import stays free of the optional
    ``analytics`` extra.
    """
    import plotly.graph_objects as go

    if isinstance(fig_dict_or_figure, go.Figure):
        return fig_dict_or_figure
    return go.Figure(fig_dict_or_figure)


def export_figure_html(fig_dict_or_figure: Any, out_dir: str | Path, basename: str) -> Path:
    """Write a figure to a standalone interactive HTML file and return its path.

    Parameters
    ----------
    fig_dict_or_figure :
        A Plotly :class:`~plotly.graph_objects.Figure` or a figure ``dict``.
    out_dir :
        Destination directory; created (with parents) if it does not exist.
    basename :
        File stem (without extension); ``.html`` is appended.

    The HTML embeds Plotly from the CDN (``include_plotlyjs="cdn"``) and is a
    complete document (``full_html=True``), so it opens directly in a browser.
    """
    name = _safe_basename(basename)
    fig = _to_figure(fig_dict_or_figure)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.html"
    html = fig.to_html(include_plotlyjs="cdn", full_html=True)
    path.write_text(html, encoding="utf-8")
    return path


def export_figure_image(fig_dict_or_figure: Any, out_dir: str | Path, basename: str, fmt: str = "png") -> Path | None:
    """Write a static image (PNG/SVG) via Plotly + kaleido; return its path.

    Returns ``None`` (without raising) when the ``kaleido`` backend is not
    installed, so the caller can surface a "static export needs kaleido" message
    and continue. ``fmt`` is one of ``"png"`` or ``"svg"``.
    """
    fmt = fmt.lower().lstrip(".")
    if fmt not in ("png", "svg"):
        raise ValueError(f"Unsupported image format {fmt!r}. Use 'png' or 'svg'.")

    try:
        import kaleido  # noqa: F401  (presence check only)
    except ImportError:
        return None

    name = _safe_basename(basename)
    fig = _to_figure(fig_dict_or_figure)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.{fmt}"
    fig.write_image(str(path), format=fmt)
    return path
