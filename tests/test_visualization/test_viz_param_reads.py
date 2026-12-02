"""Visualize-page CSV reads go through ``get_param``, not raw ``params.get``.

The figure/export helpers used to read the CSV with ``int(params.get(...))`` and
``str(params.get(...)).lower() == "true"``. A cleared cell in
``processing_parameters.csv`` reads as ``""`` (not missing), so ``int("")``
raised and killed the page, and a typo in a boolean cell silently became
``False`` instead of falling back to the documented default.

The export range guards live in the typed export requests
(``bfs2.types.requests``): ``get_param`` converts ints with ``int(float(val))``,
so "0.5" becomes 0, and a montage with zero columns divided by zero. Validating
at construction makes that whole category unrepresentable instead of patching
one call site at a time.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest

import bfs2.ui.streamlit_app.pages.visualize as viz
from bfs2.types.requests import MontageExportRequest, TimepointSeriesExportRequest


@pytest.mark.unit
def test_setup_figure_empty_csv_cells_fall_back_to_defaults():
    """Test that setup_figure uses defaults when CSV cells are blank."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    params = {
        "fig_width": "",
        "fig_height": "",
        "fig_dpi": "",
        "fig_style": "",
        "fig_fontsize": "",
    }

    # rc_context: setup_figure mutates the global rcParams (font.size) and calls
    # plt.style.use, neither of which closing the figure undoes.
    with matplotlib.rc_context():
        fig, _ax = viz.setup_figure(params)
        try:
            assert fig.get_figwidth() == pytest.approx(8.0)
            assert fig.get_figheight() == pytest.approx(6.0)
            assert fig.dpi == pytest.approx(300)
            assert matplotlib.rcParams["font.size"] == pytest.approx(12)
        finally:
            matplotlib.pyplot.close(fig)


@pytest.mark.unit
def test_setup_figure_accepts_float_strings_for_int_params():
    """Test that setup_figure parses '300.0' from a spreadsheet round-trip."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    with matplotlib.rc_context():
        fig, _ax = viz.setup_figure({"fig_dpi": "150.0", "fig_fontsize": "10.0"})
        try:
            assert fig.dpi == pytest.approx(150)
            # "10.0" must survive the int conversion get_param does for int defaults
            assert matplotlib.rcParams["font.size"] == pytest.approx(10)
        finally:
            matplotlib.pyplot.close(fig)


# The four export range guards below used to be ``st.error`` + ``return``
# stopgaps inside two exporters. They are now enforced where the request is
# built, so an out-of-range value cannot reach the arithmetic at all -- and
# every path that constructs a request gets the check, not just the two
# functions that had been patched.


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "expected_in_message"),
    [("0", "montage_cols is 0"), ("0.5", "montage_cols is '0.5'"), ("-2", "montage_cols is -2")],
)
def test_montage_request_rejects_non_positive_columns(tmp_path, value: str, expected_in_message: str):
    """Test that building the request rejects a bad montage_cols.

    ``get_param`` truncates ("0.5" -> 0), so an unguarded value reaches the grid
    math and raises ZeroDivisionError on ``(n_panels + n_cols - 1) // n_cols``.
    A fractional cell is rejected against the RAW text, so the message quotes
    "0.5" rather than the 0 it would have become.
    """
    with pytest.raises(ValueError) as excinfo:
        MontageExportRequest.from_params({"montage_cols": value}, tmp_path / "out.png", tmp_path)

    message = str(excinfo.value)
    assert expected_in_message in message, f"Error must name montage_cols and its actual value; got {message!r}."
    assert "1 or greater" in message, f"Error must state the valid range for montage_cols; got {message!r}."
    assert "processing_parameters.csv" in message, f"Error must say where to fix it; got {message!r}."


@pytest.mark.unit
def test_montage_request_rejects_negative_spacing(tmp_path):
    """Test that a negative montage_spacing is rejected, not used as a size."""
    with pytest.raises(ValueError) as excinfo:
        MontageExportRequest.from_params({"montage_spacing": "-5"}, tmp_path / "out.png", tmp_path)

    message = str(excinfo.value)
    assert "montage_spacing is -5" in message and "0 or greater" in message, (
        f"Error must name montage_spacing, its value, and valid range; got {message!r}."
    )


@pytest.mark.unit
@pytest.mark.parametrize("value", ["0", "0.5", "-1"])
def test_timepoint_series_request_rejects_non_positive_step(tmp_path, value: str):
    """Test that a series_step below 1 is rejected instead of reaching range()."""
    with pytest.raises(ValueError) as excinfo:
        TimepointSeriesExportRequest.from_params({"series_step": value}, tmp_path / "out.tif", tmp_path)

    message = str(excinfo.value)
    assert "series_step is" in message and "1 or greater" in message, (
        f"Error must name series_step, its value, and valid range; got {message!r}."
    )


@pytest.mark.unit
def test_timepoint_series_request_rejects_negative_frame_count(tmp_path):
    """Test that a negative series_num is rejected, not treated as 'all frames'."""
    with pytest.raises(ValueError) as excinfo:
        TimepointSeriesExportRequest.from_params({"series_num": "-3"}, tmp_path / "out.tif", tmp_path)

    message = str(excinfo.value)
    assert "series_num is -3" in message and "0 or greater" in message, (
        f"Error must name series_num, its value, and valid range; got {message!r}."
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("export_type", "export_format", "params", "expected_in_message"),
    [
        ("Montage", "PNG", {"montage_cols": "0"}, "montage_cols is 0"),
        ("Montage", "PNG", {"montage_spacing": "-5"}, "montage_spacing is -5"),
        ("Timepoint Series", "TIFF", {"series_step": "0"}, "series_step is 0"),
        ("Timepoint Series", "TIFF", {"series_num": "-3"}, "series_num is -3"),
        # Truncation cases: "-0.5" becomes 0, which passes the >= 0 bound while
        # meaning "no gap" / "export ALL frames" -- a different setting entirely.
        ("Montage", "PNG", {"montage_spacing": "-0.5"}, "montage_spacing is '-0.5'"),
        ("Timepoint Series", "TIFF", {"series_num": "-0.5"}, "series_num is '-0.5'"),
    ],
)
def test_run_export_reports_an_out_of_range_parameter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    export_type: str,
    export_format: str,
    params: dict,
    expected_in_message: str,
):
    """Test that the user still sees the rejection, and no exporter runs.

    Moving the guards into the request must not turn a named, actionable
    message into an unhandled crash or -- worse -- a silent success.
    """
    errors: list[str] = []
    monkeypatch.setattr(viz.st, "error", errors.append)
    monkeypatch.setattr(viz.st, "success", lambda m: pytest.fail(f"claimed success on a bad parameter: {m}"))
    monkeypatch.setattr(viz.st, "spinner", lambda *_a, **_k: contextlib.nullcontext())
    for name in ("export_montage", "export_timepoint_series"):
        monkeypatch.setattr(viz, name, lambda *_a, **_k: pytest.fail("an exporter ran with an out-of-range parameter"))

    result = viz.run_export(export_type, export_format, str(tmp_path), "out", params, tmp_path)

    assert len(errors) == 1, f"Expected exactly one st.error call; got {errors}."
    assert expected_in_message in errors[0], f"Error must name the parameter and its value; got {errors[0]!r}."
    assert not result.success, "an export rejected at construction must not report success"
    assert result.error_message and expected_in_message in result.error_message


@pytest.mark.unit
def test_run_export_creates_the_directory_the_request_resolved(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Test that a relative Export Directory lands under project_root, not the CWD.

    ``run_export`` used to mkdir the raw Export Directory text before building
    the request. A relative entry therefore created a directory beside the
    process CWD while the request anchored the destination under project_root,
    leaving the exporter writing into a directory that does not exist.
    """
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    project_root = tmp_path / "proj"
    project_root.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(viz.st, "spinner", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(viz.st, "error", lambda *_a, **_k: None)
    monkeypatch.setattr(viz.st, "success", lambda *_a, **_k: None)

    written: list = []

    def fake_export(request):
        written.append(request.output_file)
        # Fails with FileNotFoundError if run_export made the wrong directory.
        request.output_file.write_bytes(b"png")

    monkeypatch.setattr(viz, "export_montage", fake_export)

    result = viz.run_export("Montage", "PNG", "visualizations", "out", {}, project_root)

    assert result.success, result.error_message
    assert written == [project_root / "visualizations" / "out.png"], written
    assert not (cwd / "visualizations").exists(), "no directory may be created beside the CWD"


@pytest.mark.unit
def test_every_registered_export_type_reaches_an_exporter(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Test that every offered Export Type actually dispatches to an exporter.

    The picker's options are ``EXPORT_REQUEST_TYPES``, so a type listed there
    with no branch in the dispatch chain is offered to the user and then falls
    through. Exercising the synthetic entry alone would not notice a REAL
    branch going missing.
    """

    def write_output(request):
        request.output_file.write_bytes(b"output")

    for exporter_name in (
        "export_max_projection",
        "export_zstack_movie",
        "export_track_overlay",
        "export_feature_heatmap",
        "export_montage",
        "export_timepoint_series",
    ):
        monkeypatch.setattr(viz, exporter_name, write_output)
    monkeypatch.setattr(viz.st, "spinner", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(viz.st, "success", lambda *_a, **_k: None)
    monkeypatch.setattr(viz.st, "error", lambda message: pytest.fail(f"export reported an error: {message}"))

    for export_type in viz.EXPORT_REQUEST_TYPES:
        result = viz.run_export(export_type, "PNG", str(tmp_path), export_type, {}, tmp_path)
        assert result.success, f"{export_type}: {result.error_message}"


@pytest.mark.unit
def test_a_failed_export_names_the_export_and_its_destination(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Test that a raising exporter still yields an identifiable failure.

    ``error_message`` is the only record a non-UI caller gets, and the bare
    exception text says neither which export failed nor where it was writing.
    """
    monkeypatch.setattr(viz.st, "spinner", lambda *_a, **_k: contextlib.nullcontext())
    errors: list[str] = []
    monkeypatch.setattr(viz.st, "error", errors.append)

    def boom(_request):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(viz, "export_montage", boom)

    result = viz.run_export("Montage", "PNG", str(tmp_path), "out", {}, tmp_path)

    assert not result.success
    for text in ("Montage", str(tmp_path / "out.png"), "disk on fire"):
        assert text in result.error_message, f"{text!r} missing from {result.error_message!r}"
    assert errors == [result.error_message], errors


@pytest.mark.unit
def test_an_export_type_with_no_exporter_reports_an_error(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Test that the request table and the dispatch chain cannot drift apart.

    Adding an Export Type to ``EXPORT_REQUEST_TYPES`` without wiring an exporter
    would otherwise fall through the chain and silently export nothing.
    """
    monkeypatch.setitem(viz.EXPORT_REQUEST_TYPES, "Hologram", MontageExportRequest)
    errors: list[str] = []
    monkeypatch.setattr(viz.st, "error", errors.append)
    monkeypatch.setattr(viz.st, "spinner", lambda *_a, **_k: contextlib.nullcontext())

    result = viz.run_export("Hologram", "PNG", str(tmp_path), "out", {}, tmp_path)

    assert not result.success
    assert errors and "No exporter is wired for export type 'Hologram'" in errors[0], errors


@pytest.mark.unit
def test_repeating_a_timepoint_series_export_is_still_reported_as_success(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Test that rewriting the frames of an existing series counts as output.

    ``export_timepoint_series`` writes its frames into ``<export_name>/`` rather
    than to output_file. Comparing only the top-level entries misses the second
    run: rewriting a frame does not change the containing directory's mtime, so
    a successful re-export was reported as "produced no output".
    """
    monkeypatch.setattr(viz.st, "spinner", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(viz.st, "success", lambda *_a, **_k: None)
    errors: list[str] = []
    monkeypatch.setattr(viz.st, "error", errors.append)

    frames = [b"frame-one", b"frame-two-longer"]

    def fake_export(request):
        frame_dir = request.output_file.parent / request.output_file.stem
        frame_dir.mkdir(parents=True, exist_ok=True)
        (frame_dir / "frame_0000.tif").write_bytes(frames.pop(0))

    monkeypatch.setattr(viz, "export_timepoint_series", fake_export)

    first = viz.run_export("Timepoint Series", "TIFF", str(tmp_path), "series", {}, tmp_path)
    second = viz.run_export("Timepoint Series", "TIFF", str(tmp_path), "series", {}, tmp_path)

    assert first.success, first.error_message
    assert second.success, f"a re-export that rewrote its frames must not report failure; errors={errors}"
    assert any(p.name == "frame_0000.tif" for p in second.output_files), second.output_files
    for result in (first, second):
        assert all(p.is_file() for p in result.output_files), (
            f"output_files must list files, not the containing directory; got {result.output_files}"
        )


@pytest.mark.unit
def test_a_subdirectory_created_by_an_export_is_not_reported_as_an_output(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Test that a directory inside the frame directory is never called output.

    The success walk recurses into ``<export_name>/``, and ``rglob`` yields the
    directories it passes through as well as the files. A series exported into
    per-channel subdirectories therefore puts a *directory* in the produced set
    -- it is absent from the before-snapshot, so it always counts as changed --
    and that directory sorts ahead of the frame it contains, so it becomes both
    the head of ``output_files`` and the path quoted in "Exported to:". The
    subdirectory is created during the run rather than before it, so the
    comparison does not depend on a directory mtime changing (Windows resolves
    those to the ~15.6 ms system tick).
    """
    monkeypatch.setattr(viz.st, "spinner", lambda *_a, **_k: contextlib.nullcontext())
    successes: list[str] = []
    monkeypatch.setattr(viz.st, "success", successes.append)
    errors: list[str] = []
    monkeypatch.setattr(viz.st, "error", errors.append)

    def fake_export(request):
        channel_dir = request.output_file.parent / request.output_file.stem / "C0"
        channel_dir.mkdir(parents=True, exist_ok=True)
        (channel_dir / "frame_0000.tif").write_bytes(b"frame")

    monkeypatch.setattr(viz, "export_timepoint_series", fake_export)

    result = viz.run_export("Timepoint Series", "TIFF", str(tmp_path), "series", {}, tmp_path)

    assert errors == [], errors
    assert result.success, result.error_message
    assert result.output_files == [tmp_path / "series" / "C0" / "frame_0000.tif"], (
        f"only files are outputs; got {result.output_files}"
    )
    assert successes == [f"Exported to: {tmp_path / 'series' / 'C0' / 'frame_0000.tif'}"], successes


@pytest.mark.unit
def test_export_requests_reject_a_missing_project_root(tmp_path):
    """Test that project_root is required, rather than defaulting to the CWD.

    Every exporter reads the project tree, so a request without one would glob
    whatever directory the process happens to be in.
    """
    with pytest.raises(ValueError, match="project_root is required"):
        MontageExportRequest(output_file=tmp_path / "out.png")


def _stub_visualize_page(monkeypatch: pytest.MonkeyPatch, project_root, rendered: list, errors: list) -> None:
    """Point ``render_visualize_page`` at recorders, leaving its own logic alone.

    The four tab renderers record the project_root they were handed, which is
    what the page's resolution step is judged on.
    """
    monkeypatch.setattr(viz.st, "subheader", lambda *_a, **_k: None)
    monkeypatch.setattr(viz.st, "error", errors.append)
    monkeypatch.setattr(viz.st, "tabs", lambda labels, **_kw: [contextlib.nullcontext() for _ in labels])
    monkeypatch.setattr(viz, "get_params", lambda *_a, **_k: {})
    monkeypatch.setattr(viz, "get_state", lambda key, default=None: project_root if key == "project_root" else default)
    for name in ("render_napari_tab", "render_preview_tab", "render_export_tab", "render_figures_tab"):
        monkeypatch.setattr(viz, name, lambda _params, root: rendered.append(root))


@pytest.mark.unit
@pytest.mark.parametrize("blank", ["", "   ", None])
def test_render_visualize_page_refuses_a_blank_project_root(monkeypatch: pytest.MonkeyPatch, blank):
    """Test that a cleared Project Root stops the page instead of reading the CWD.

    The sidebar's Project Root is free text, so the session value can be blank
    -- and ``Path("")`` is the process CWD, exactly the fallback the typed
    export requests exist to refuse (a ``None`` value used to raise TypeError
    out of the page instead). Judged at the page, so what is pinned is that no
    tab is ever handed a CWD-derived root, not that a helper exists.
    """
    rendered: list = []
    errors: list[str] = []
    _stub_visualize_page(monkeypatch, blank, rendered, errors)

    viz.render_visualize_page()

    assert rendered == [], f"no tab may run against the CWD; got {rendered}"
    assert errors and "Project Root is empty" in errors[0], errors


@pytest.mark.unit
@pytest.mark.parametrize("relative", ["project", Path("project")])
def test_render_visualize_page_gives_every_tab_an_absolute_project_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path, relative
):
    """Test that a relative Project Root is made absolute once, before any tab.

    Every tab globs the project tree and the export requests refuse a relative
    project_root outright, so the relative-to-absolute step belongs here -- and
    all four tabs must get the same resolved path.
    """
    monkeypatch.chdir(tmp_path)
    rendered: list = []
    errors: list[str] = []
    _stub_visualize_page(monkeypatch, relative, rendered, errors)

    viz.render_visualize_page()

    assert errors == [], errors
    expected = (Path.cwd() / "project").resolve()
    assert rendered == [expected] * 4, f"every tab must receive the resolved root; got {rendered}"


def _capture_export(monkeypatch: pytest.MonkeyPatch, errors: list[str]) -> list:
    """Stub the export tab's Streamlit calls and record which exporters ran."""
    ran: list = []
    monkeypatch.setattr(viz.st, "spinner", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(viz.st, "success", lambda *_a, **_k: None)
    monkeypatch.setattr(viz.st, "error", errors.append)

    def _write(request):
        ran.append(request)
        request.output_file.parent.mkdir(parents=True, exist_ok=True)
        request.output_file.write_bytes(b"output")

    monkeypatch.setattr(viz, "export_max_projection", _write)
    return ran


@pytest.mark.unit
@pytest.mark.parametrize("name", ["sub/out", "../out", "out/"])
def test_run_export_rejects_a_file_name_carrying_a_directory_part(monkeypatch: pytest.MonkeyPatch, tmp_path, name: str):
    """Test that File Name must be one path component, not a path.

    ``run_export`` derives the destination from ``<Export Directory>/<File
    Name>.<ext>`` but reports success by globbing ``File Name*`` inside
    ``request.output_dir`` -- which a separator moves to ``<Export
    Directory>/sub``. The export then writes its file and is reported as
    "produced no output"; ``../`` additionally walks out of the Export
    Directory the user chose. The two derivations of the name are only
    consistent when File Name is a single component, so require it.
    """
    errors: list[str] = []
    ran = _capture_export(monkeypatch, errors)

    result = viz.run_export("Max Projection", "TIFF", str(tmp_path), name, {}, tmp_path)

    assert ran == [], f"the export must be refused before it writes anything; ran={ran}"
    assert not result.success
    assert errors == [result.error_message], errors
    for text in ("File Name", repr(name), "Export Directory"):
        assert text in result.error_message, f"{text} missing from {result.error_message!r}"


@pytest.mark.unit
@pytest.mark.parametrize("name", ["max.proj.v2", "scan 01", "out."])
def test_run_export_accepts_a_plain_file_name_containing_dots(monkeypatch: pytest.MonkeyPatch, tmp_path, name: str):
    """Test that the directory-part guard does not reject ordinary names.

    ``.`` and ``..`` are directory parts but a dot inside a name is not, and a
    guard written as "contains a dot" or "contains a space" would refuse names
    that work today.
    """
    errors: list[str] = []
    ran = _capture_export(monkeypatch, errors)

    result = viz.run_export("Max Projection", "TIFF", str(tmp_path), name, {}, tmp_path)

    assert errors == [], errors
    assert result.success, result.error_message
    assert len(ran) == 1
    assert result.output_files == [tmp_path / f"{name}.tiff"], result.output_files
