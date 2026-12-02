"""Unit tests for Data Viewer figure export helpers (bfs2.analytics.figure_export)."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import re
import sys
import types
from datetime import datetime
from pathlib import Path

import pytest

pytest.importorskip("plotly")

import plotly.graph_objects as go  # noqa: E402

import bfs2.analytics.figure_export as fe  # noqa: E402
from bfs2.analytics.figure_export import (  # noqa: E402
    default_export_dir,
    export_figure_html,
    export_figure_image,
)

_HAS_KALEIDO = importlib.util.find_spec("kaleido") is not None

# The message plotly 6.1+/7.x raises (plotly/io/_kaleido.py PLOTLY_GET_CHROME_ERROR_MSG)
# when kaleido 1.x cannot find Chrome, chained from choreographer's ChromeNotFoundError.
_PLOTLY_CHROME_MSG = (
    "\n\nKaleido requires Google Chrome to be installed.\n\nEither download and install Chrome "
    "yourself following Google's instructions for your operating system,\nor install it from "
    "your terminal by running:\n\n    $ plotly_get_chrome\n\n"
)
# plotly/io/_kaleido.py KALEIDO_REQUIRED_MSG: kaleido present but older than 1.0.
_PLOTLY_KALEIDO_REQUIRED_MSG = (
    "\nImage export requires the Kaleido package, v1.0.0 or greater,\nwhich can be installed "
    'using pip:\n\n    $ pip install --upgrade "kaleido>=1"\n'
)
# plotly 5.x's to_image when kaleido 1.x is installed: it cannot import kaleido's old scope API.
_PLOTLY5_KALEIDO_REQUIRED_MSG = (
    '\nImage export using the "kaleido" engine requires the kaleido package,\nwhich can be installed '
    "using pip:\n    $ pip install -U kaleido\n"
)
_TS = datetime(2026, 11, 12, 12, 6, 48)


def _figure() -> go.Figure:
    return go.Figure(data=[go.Scatter(x=[0, 1, 2], y=[1, 3, 2])])


@pytest.mark.unit
def test_default_export_dir_uses_visualizations_exports_convention():
    """Test that default_export_dir nests visualizations/exports under the root."""
    assert default_export_dir("/proj") == Path("/proj") / "visualizations" / "exports"


@pytest.mark.unit
def test_export_figure_html_writes_standalone_plotly_file(tmp_path):
    """Test that export_figure_html writes a file whose contents reference plotly."""
    out = export_figure_html(_figure(), tmp_path / "exports", "chart")

    assert out == tmp_path / "exports" / "chart.html"
    assert out.exists()
    contents = out.read_text(encoding="utf-8")
    assert "plotly" in contents.lower()


@pytest.mark.unit
def test_export_figure_html_accepts_dict_input(tmp_path):
    """Test that export_figure_html coerces a figure dict into a Figure."""
    out = export_figure_html(_figure().to_dict(), tmp_path, "from_dict")

    assert out.exists()
    assert "plotly" in out.read_text(encoding="utf-8").lower()


@pytest.mark.unit
def test_export_figure_html_creates_missing_directories(tmp_path):
    """Test that export_figure_html creates nested out_dir parents."""
    nested = tmp_path / "a" / "b" / "c"
    out = export_figure_html(_figure(), nested, "deep")

    assert out.exists()
    assert out.parent == nested


@pytest.mark.unit
def test_export_figure_image_kaleido_missing_raises_unavailable_with_pip_hint(tmp_path, monkeypatch):
    """Test that a missing kaleido raises FigureExportUnavailable naming the install command.

    Regression: it returned None, leaving the caller to guess the cause, while the
    missing-Chrome case raised a bare RuntimeError; both now raise one type carrying the fix.
    """
    monkeypatch.setitem(sys.modules, "kaleido", None)  # makes `import kaleido` raise ImportError

    with pytest.raises(fe.FigureExportUnavailable, match="pip install kaleido") as excinfo:
        export_figure_image(_figure(), tmp_path / "exports", "img", fmt="png")

    assert isinstance(excinfo.value, RuntimeError)
    assert "PNG" in str(excinfo.value)
    assert "HTML export works" in str(excinfo.value)
    assert not (tmp_path / "exports").exists()


def _fake_kaleido(monkeypatch) -> None:
    """Make ``import kaleido`` succeed whether or not it is installed (CI has none)."""
    if not _HAS_KALEIDO:
        monkeypatch.setitem(sys.modules, "kaleido", types.ModuleType("kaleido"))


class ChromeNotFoundError(RuntimeError):
    """Stand-in for choreographer's error of the same name (matched by class name)."""


def _raise_plotly_chrome_error(*_args, **_kwargs):
    # Mirrors plotly.io._kaleido.to_image: `except ChromeNotFoundError: raise RuntimeError(...)`.
    try:
        raise ChromeNotFoundError("Chrome not found")
    except ChromeNotFoundError:
        raise RuntimeError(_PLOTLY_CHROME_MSG)  # noqa: B904 - reproduces plotly's implicit chaining


@pytest.mark.unit
def test_export_figure_image_chrome_missing_raises_unavailable_with_get_chrome_hint(tmp_path, monkeypatch):
    """Test that kaleido 1.x without Chrome raises FigureExportUnavailable, not a bare RuntimeError.

    Regression: the RuntimeError plotly raises escaped the viewer's export callback.
    """
    _fake_kaleido(monkeypatch)
    monkeypatch.delenv("BROWSER_PATH", raising=False)
    monkeypatch.setattr(go.Figure, "write_image", _raise_plotly_chrome_error)

    with pytest.raises(fe.FigureExportUnavailable, match="plotly_get_chrome") as excinfo:
        export_figure_image(_figure(), tmp_path, "img", fmt="svg")

    message = str(excinfo.value)
    assert "SVG" in message
    assert "Google Chrome" in message
    assert "HTML export works" in message
    assert "BROWSER_PATH" not in message
    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert not (tmp_path / "img.svg").exists()


@pytest.mark.unit
def test_export_figure_image_chrome_missing_names_the_browser_path_it_tried(tmp_path, monkeypatch):
    """Test that a BROWSER_PATH pointing nowhere is named in the message, since it overrides discovery."""
    _fake_kaleido(monkeypatch)
    stale = str(tmp_path / "gone" / "chrome.exe")
    monkeypatch.setenv("BROWSER_PATH", stale)
    monkeypatch.setattr(go.Figure, "write_image", _raise_plotly_chrome_error)

    with pytest.raises(fe.FigureExportUnavailable) as excinfo:
        export_figure_image(_figure(), tmp_path, "img", fmt="png")

    assert f"BROWSER_PATH={stale!r}" in str(excinfo.value)


@pytest.mark.unit
def test_export_figure_image_chrome_error_recognised_by_class_without_plotly_message(tmp_path, monkeypatch):
    """Test that a ChromeNotFoundError raised directly (kaleido called without plotly's wrapper) maps too."""
    _fake_kaleido(monkeypatch)

    def _raise(*_a, **_k):
        raise ChromeNotFoundError("No browser found")

    monkeypatch.setattr(go.Figure, "write_image", _raise)

    with pytest.raises(fe.FigureExportUnavailable, match="plotly_get_chrome"):
        export_figure_image(_figure(), tmp_path, "img", fmt="png")


class BrowserFailedError(RuntimeError):
    """Stand-in for choreographer's error of the same name (matched by class name)."""


@pytest.mark.unit
def test_export_figure_image_chrome_that_fails_to_start_raises_unavailable(tmp_path, monkeypatch):
    """Test that a Chrome that is found but will not start raises FigureExportUnavailable naming the error.

    Regression: choreographer's BrowserFailedError is a RuntimeError the classifier did not
    recognise, so it escaped the viewer's PNG/SVG export callback as a bare error.
    """
    _fake_kaleido(monkeypatch)

    def _raise(*_a, **_k):
        raise BrowserFailedError("The browser seemed to close immediately.\nmore detail")

    monkeypatch.setattr(go.Figure, "write_image", _raise)

    with pytest.raises(fe.FigureExportUnavailable, match="failed to start") as excinfo:
        export_figure_image(_figure(), tmp_path, "img", fmt="png")

    message = str(excinfo.value)
    assert message.startswith("PNG export found Chrome")
    assert "BrowserFailedError: The browser seemed to close immediately." in message
    assert "more detail" not in message
    assert "HTML export works" in message


@pytest.mark.unit
def test_unavailable_message_classifies_environment_failures_only(monkeypatch):
    """Test that unavailable_message names the fix for each kaleido setup failure and returns None otherwise."""
    monkeypatch.delenv("BROWSER_PATH", raising=False)

    assert fe.unavailable_message(RuntimeError(_PLOTLY_CHROME_MSG), "SVG").startswith("SVG export needs Google Chrome")
    assert "plotly_get_chrome" in fe.unavailable_message(RuntimeError("Kaleido requires Google Chrome"), "PNG")
    assert "plotly_get_chrome" in fe.unavailable_message(ChromeNotFoundError("gone"), "PNG")
    assert "kaleido>=1" in fe.unavailable_message(RuntimeError(_PLOTLY_KALEIDO_REQUIRED_MSG), "PNG")
    assert "failed to start" in fe.unavailable_message(BrowserFailedError("no"), "PNG")
    assert fe.unavailable_message(RuntimeError("Javascript error while rendering"), "PNG") is None


@pytest.mark.unit
def test_require_kaleido_raises_with_the_install_command_only_when_missing(monkeypatch):
    """Test that require_kaleido is silent when kaleido imports and raises FigureExportUnavailable when not."""
    _fake_kaleido(monkeypatch)
    assert fe.require_kaleido("PNG") is None

    monkeypatch.setitem(sys.modules, "kaleido", None)
    with pytest.raises(fe.FigureExportUnavailable, match="pip install kaleido") as excinfo:
        fe.require_kaleido("SVG")
    assert str(excinfo.value).startswith("SVG export needs")
    assert isinstance(excinfo.value.__cause__, ImportError)


@pytest.mark.unit
def test_export_figure_image_outdated_kaleido_raises_unavailable_with_upgrade_hint(tmp_path, monkeypatch):
    """Test that kaleido 0.x under plotly 6.1+ raises FigureExportUnavailable asking for kaleido>=1."""
    _fake_kaleido(monkeypatch)

    def _raise(*_a, **_k):
        raise RuntimeError(_PLOTLY_KALEIDO_REQUIRED_MSG)

    monkeypatch.setattr(go.Figure, "write_image", _raise)

    with pytest.raises(fe.FigureExportUnavailable, match=re.escape('pip install --upgrade "kaleido>=1"')):
        export_figure_image(_figure(), tmp_path, "img", fmt="png")


@pytest.mark.unit
def test_export_figure_image_plotly5_with_kaleido1_raises_unavailable_asking_for_newer_plotly(tmp_path, monkeypatch):
    """Test that plotly 5 under kaleido 1.x (both allowed by pyproject) is reported as a setup problem.

    plotly 5 raises a ValueError naming "the kaleido package" because kaleido 1.x dropped the
    scope API it imports; the fix is a newer plotly, not a kaleido upgrade.
    """
    _fake_kaleido(monkeypatch)
    monkeypatch.setattr(fe, "_dist_version", lambda name: {"plotly": "5.24.1", "kaleido": "1.0.0"}.get(name, "?"))

    def _raise(*_a, **_k):
        raise ValueError(_PLOTLY5_KALEIDO_REQUIRED_MSG)

    monkeypatch.setattr(go.Figure, "write_image", _raise)

    with pytest.raises(fe.FigureExportUnavailable, match=re.escape('pip install --upgrade "plotly>=6.1"')) as excinfo:
        export_figure_image(_figure(), tmp_path, "img", fmt="png")
    assert "plotly 5.24.1" in str(excinfo.value) and "kaleido 1.0.0" in str(excinfo.value)


@pytest.mark.unit
def test_export_figure_image_unrelated_value_error_propagates_unchanged(tmp_path, monkeypatch):
    """Test that a ValueError from a bad figure is not reported as a missing dependency."""
    _fake_kaleido(monkeypatch)

    def _raise(*_a, **_k):
        raise ValueError("Invalid value of type 'builtins.str' received for the 'width' property")

    monkeypatch.setattr(go.Figure, "write_image", _raise)

    with pytest.raises(ValueError, match="Invalid value") as excinfo:
        export_figure_image(_figure(), tmp_path, "img", fmt="png")
    assert not isinstance(excinfo.value, fe.FigureExportUnavailable)


@pytest.mark.unit
def test_export_figure_image_unrelated_runtime_error_propagates_unchanged(tmp_path, monkeypatch):
    """Test that a genuine render failure is not dressed up as a missing dependency."""
    _fake_kaleido(monkeypatch)

    def _raise(*_a, **_k):
        raise RuntimeError("Javascript error while rendering")

    monkeypatch.setattr(go.Figure, "write_image", _raise)

    with pytest.raises(RuntimeError, match="Javascript error") as excinfo:
        export_figure_image(_figure(), tmp_path, "img", fmt="png")

    assert not isinstance(excinfo.value, fe.FigureExportUnavailable)


@pytest.mark.unit
def test_export_figure_image_real_kaleido_with_stale_browser_path_raises_unavailable(tmp_path, monkeypatch):
    """Test the real kaleido 1.x path: a BROWSER_PATH that does not exist raises FigureExportUnavailable."""
    pytest.importorskip("kaleido")
    if int(importlib.metadata.version("kaleido").split(".")[0]) < 1:
        pytest.skip("kaleido 0.x bundles its own browser; the Chrome lookup is a kaleido 1.x path")
    monkeypatch.setenv("BROWSER_PATH", str(tmp_path / "nonexistent" / "chrome.exe"))

    with pytest.raises(fe.FigureExportUnavailable, match="plotly_get_chrome"):
        export_figure_image(_figure(), tmp_path / "exports", "img", fmt="png")

    assert not (tmp_path / "exports" / "img.png").exists()


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_KALEIDO, reason="requires kaleido for static image export")
def test_export_figure_image_writes_png_when_kaleido_available(tmp_path):
    """Test that export_figure_image writes a PNG when kaleido is available."""
    out = export_figure_image(_figure(), tmp_path / "exports", "img", fmt="png")

    assert out == tmp_path / "exports" / "img.png"
    assert out.exists()
    assert out.stat().st_size > 0


@pytest.mark.unit
def test_export_figure_image_rejects_unsupported_format(tmp_path):
    """Test that export_figure_image raises ValueError for an unsupported format."""
    with pytest.raises(ValueError, match="png.*svg"):
        export_figure_image(_figure(), tmp_path, "img", fmt="pdf")


@pytest.mark.unit
def test_export_figure_html_traversal_basename_stays_inside_out_dir(tmp_path):
    """Test that a "../x" basename cannot escape out_dir."""
    out_dir = tmp_path / "exports"
    out = export_figure_html(_figure(), out_dir, "../escape")

    assert out == out_dir / "escape.html"
    assert out.parent == out_dir
    assert not (tmp_path / "escape.html").exists()


@pytest.mark.unit
def test_export_figure_html_absolute_basename_stays_inside_out_dir(tmp_path):
    """Test that an absolute basename is reduced to its filename component."""
    out_dir = tmp_path / "exports"
    out = export_figure_html(_figure(), out_dir, "/etc/passwd")

    assert out == out_dir / "passwd.html"
    assert out.parent == out_dir


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["", "..", "../.."])
def test_export_figure_html_rejects_empty_or_traversal_basename(tmp_path, bad):
    """Test that empty/dot/traversal-only basenames raise ValueError."""
    with pytest.raises(ValueError, match="basename"):
        export_figure_html(_figure(), tmp_path, bad)


# --- offline HTML -------------------------------------------------------------


@pytest.mark.unit
def test_export_figure_html_inlines_plotlyjs_by_default(tmp_path):
    """Test that the default HTML carries plotly.js inline, so it renders offline.

    Regression: the export loaded plotly.js from cdn.plot.ly and opened blank without a network.
    """
    out = export_figure_html(_figure(), tmp_path, "chart")

    contents = out.read_text(encoding="utf-8")
    # The bundle itself names cdn.plot.ly (geo topojson default), so look for the <script src>.
    assert not re.search(r"<script[^>]*\ssrc=", contents)
    assert "Plotly.newPlot" in contents
    # The minified bundle itself (~4.8 MB for plotly.js 3.x), not a <script src=...> stub.
    assert out.stat().st_size > 1_000_000


@pytest.mark.unit
def test_export_figure_html_cdn_mode_references_the_cdn(tmp_path):
    """Test that plotlyjs='cdn' keeps the small CDN-backed document."""
    out = export_figure_html(_figure(), tmp_path, "chart", plotlyjs="cdn")

    contents = out.read_text(encoding="utf-8")
    assert re.search(r"<script[^>]*\ssrc=\"https://cdn\.plot\.ly/", contents)
    assert out.stat().st_size < 200_000


@pytest.mark.unit
def test_export_figure_html_rejects_unknown_plotlyjs_mode_before_writing(tmp_path):
    """Test that an unknown plotlyjs value raises ValueError naming the valid ones and writes nothing."""
    with pytest.raises(ValueError, match="inline.*cdn"):
        export_figure_html(_figure(), tmp_path / "exports", "chart", plotlyjs="directory")  # type: ignore[arg-type]

    assert not (tmp_path / "exports").exists()


# --- export_basename ----------------------------------------------------------


@pytest.mark.unit
def test_export_basename_joins_every_token_in_order():
    """Test the full bfs_<kind>_<project>_<scene>_<chart>_<feature>_<ts> layout."""
    name = fe.export_basename(
        "chart", project="lattice_proj", scene="S0", chart_type="box", feature="Volume (um^3)", ts=_TS
    )

    assert name == "bfs_chart_lattice-proj_S0_box_Volume-um-3_20261112_120648"


@pytest.mark.unit
def test_export_basename_drops_missing_tokens():
    """Test that None/empty tokens leave no empty segment behind."""
    assert fe.export_basename("outliers", project=None, scene="", feature="  ", ts=_TS) == (
        "bfs_outliers_20261112_120648"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "project",
    ["/data/projects/my_proj", r"C:\data\projects\my_proj", "C:/data/projects/my_proj/", Path("projects") / "my_proj"],
)
def test_export_basename_uses_the_last_component_of_a_project_path(project):
    """Test that a project root path contributes only its folder name, on either separator."""
    assert fe.export_basename("chart", project=project, ts=_TS) == "bfs_chart_my-proj_20261112_120648"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kind", "feature"),
    [
        ("../../etc", "passwd"),
        ("chart", r"..\..\Windows\System32"),
        ("chart", 'a/b:c*d?e"f<g>h|i'),
        ("chart", "Volume (µm³) "),
        ("chart", "trailing dot."),
    ],
)
def test_export_basename_is_one_safe_filename_component(kind, feature):
    """Test that no input can produce a separator, traversal, reserved or non-ASCII character."""
    name = fe.export_basename(kind, scene="S1", feature=feature, ts=_TS)

    assert re.fullmatch(r"[A-Za-z0-9_-]+", name), name
    assert ".." not in name
    assert Path(name).name == name
    assert fe._safe_basename(name) == name
    assert name.startswith("bfs_")


@pytest.mark.unit
def test_export_basename_cannot_carry_a_path():
    """Test that separators, traversal and drive colons are stripped from every token, the timestamp too."""
    name = fe.export_basename(
        "../chart", project="../../etc", scene="C:\\Windows\\System32", feature="a/b", ts="x/../y"
    )

    assert Path(name).name == name
    assert name == "bfs_chart_etc_C-Windows-System32_a-b_x-y"


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["", "   ", "../..", "µ"])
def test_export_basename_rejects_a_kind_with_no_usable_characters(kind):
    """Test that the required kind token cannot sanitise away to nothing."""
    with pytest.raises(ValueError, match="kind"):
        fe.export_basename(kind, ts=_TS)


@pytest.mark.unit
def test_export_basename_caps_the_length_and_keeps_the_timestamp():
    """Test that long tokens are shortened (longest first) while kind, scene and the timestamp survive."""
    name = fe.export_basename(
        "chart",
        project="p" * 300,
        scene="S12",
        chart_type="violin",
        feature="cp_Intensity_" + "x" * 500,
        ts=_TS,
    )

    assert len(name) <= fe.EXPORT_BASENAME_MAX_LEN
    assert name.startswith("bfs_chart_p")
    assert "_S12_violin_cp-Intensity-" in name
    assert name.endswith("_20261112_120648")


@pytest.mark.unit
def test_export_basename_formats_string_and_default_timestamps():
    """Test that a string ts is sanitised (keeping '_') and a missing ts is the current time."""
    assert fe.export_basename("chart", ts="2026-11-12T12:06:48") == "bfs_chart_2026-11-12T12-06-48"
    assert re.fullmatch(r"bfs_chart_\d{8}_\d{6}", fe.export_basename("chart"))


@pytest.mark.unit
def test_export_basename_round_trips_through_the_html_writer(tmp_path):
    """Test that an export_basename stem is written verbatim by export_figure_html."""
    stem = fe.export_basename("chart", project="proj", scene="S0", chart_type="scatter", feature="area", ts=_TS)

    out = export_figure_html(_figure(), tmp_path, stem, plotlyjs="cdn")

    assert out == tmp_path / f"{stem}.html"
