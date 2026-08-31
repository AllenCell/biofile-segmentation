"""Unit tests for the Visualize page's file discovery and export (N20-N23).

These are the paths that decide which scene a user exports, whether the export
honours the parameters the UI collected, and whether "Exported to: ..." is true.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("tifffile")

import tifffile  # noqa: E402

from bfs2.types.requests import MaxProjectionExportRequest, MontageExportRequest  # noqa: E402
from bfs2.ui.streamlit_app.pages.visualize import (  # noqa: E402
    export_max_projection,
    find_image_files,
)

pytestmark = pytest.mark.unit


def _build_projection_request(out, project_root, **overrides):
    """Build the typed request export_max_projection now takes."""
    return MaxProjectionExportRequest(output_file=out, project_root=project_root, **overrides)


def _write_project(root, scenes=("exp_S1", "exp_S0"), channels=(0, 1), timepoints=3, shape=(6, 16, 16)):
    """Write the layout raw_extraction actually produces."""
    for scene in scenes:
        d = root / "preprocessed" / scene
        d.mkdir(parents=True, exist_ok=True)
        for c in channels:
            for t in range(1, timepoints + 1):
                tifffile.imwrite(d / f"{scene}_C{c}_T{t:04d}.tif", np.full(shape, t * 10 + c, np.uint16))
    return root


# --------------------------------------------------------------------- N23
def test_scene_choice_is_deterministic(tmp_path):
    """Test that the scene picked does not depend on filesystem order.

    ``subdirs[0]`` came from an unsorted ``iterdir()``, so which scene a user
    exported varied between machines and runs.
    """
    _write_project(tmp_path)
    files = find_image_files(tmp_path, "preprocessed")
    assert files, "expected to find files under the real layout"
    assert files[0].parent.name == "exp_S0", "scenes must be sorted, not filesystem-ordered"


def test_nested_crop_layout_is_found(tmp_path):
    """Test that a deeper layout is discovered.

    Crop outputs nest as ``preprocessed/Raw_Crop/S0/*.tif``; a one-level glob
    returned nothing at all, so the export silently had no input.
    """
    d = tmp_path / "preprocessed" / "Raw_Crop" / "S0"
    d.mkdir(parents=True)
    for t in range(1, 3):
        tifffile.imwrite(d / f"crop_S0_C0_T{t:04d}.tif", np.zeros((4, 8, 8), np.uint16))

    assert len(find_image_files(tmp_path, "preprocessed")) == 2


def test_only_one_channel_is_returned(tmp_path):
    """Test that channels are not interleaved.

    A scene holding C0 and C1 otherwise yields two files per timepoint, so a
    movie or montage silently alternates channels frame to frame.
    """
    _write_project(tmp_path)
    files = find_image_files(tmp_path, "preprocessed")
    channels = {f.name.split("_C")[1][0] for f in files}
    assert channels == {"0"}, f"expected a single channel, got {channels}"


def test_explicit_channel_selection(tmp_path):
    """Test that a caller can ask for a specific channel."""
    _write_project(tmp_path)
    files = find_image_files(tmp_path, "preprocessed", channel=1)
    assert files and all("_C1_" in f.name for f in files)


def test_files_are_ordered_by_timepoint(tmp_path):
    """Test that ordering follows T, not filesystem order.

    The old pattern ``_t?(\\d+)\\.tif`` never matched the real ``_T0001.tif``
    names, so every file scored 0 and the sort was a no-op.
    """
    _write_project(tmp_path, timepoints=4)
    files = find_image_files(tmp_path, "preprocessed")
    assert [f.name.split("_T")[1][:4] for f in files] == ["0001", "0002", "0003", "0004"]


def test_named_scene_selection(tmp_path):
    """Test that an explicit scene overrides the default."""
    _write_project(tmp_path)
    files = find_image_files(tmp_path, "preprocessed", scene="exp_S1")
    assert files and all(f.parent.name == "exp_S1" for f in files)


def test_unknown_scene_returns_empty(tmp_path):
    """Test that asking for a scene that does not exist yields nothing."""
    _write_project(tmp_path)
    assert find_image_files(tmp_path, "preprocessed", scene="nope") == []


def test_missing_directory_returns_empty(tmp_path):
    """Test that an absent data directory is not an error."""
    assert find_image_files(tmp_path, "preprocessed") == []


# --------------------------------------------------------------------- N22
@pytest.mark.parametrize("proj_type", ["max", "mean", "sum", "std"])
def test_projection_type_is_honoured(tmp_path, proj_type):
    """Test each projection against numpy.

    Every type previously produced a max projection, so mean/sum/std were
    silently wrong while the UI reported the requested type.
    """
    d = tmp_path / "preprocessed" / "exp_S0"
    d.mkdir(parents=True)
    volume = np.arange(6 * 8 * 8, dtype=np.uint16).reshape(6, 8, 8)
    tifffile.imwrite(d / "exp_S0_C0_T0001.tif", volume)

    out = tmp_path / f"{proj_type}.tif"
    export_max_projection(_build_projection_request(out, tmp_path, proj_type=proj_type))

    expected = {"max": volume.max, "mean": volume.mean, "sum": volume.sum, "std": volume.std}[proj_type](axis=0)
    assert np.allclose(tifffile.imread(out), expected)


def test_projections_differ_from_each_other(tmp_path):
    """Test that the four types are not all the same output.

    Guards the actual regression: previously all four wrote a max projection.
    """
    d = tmp_path / "preprocessed" / "exp_S0"
    d.mkdir(parents=True)
    tifffile.imwrite(d / "exp_S0_C0_T0001.tif", np.arange(6 * 8 * 8, dtype=np.uint16).reshape(6, 8, 8))

    means = set()
    for proj_type in ("max", "mean", "sum", "std"):
        out = tmp_path / f"{proj_type}.tif"
        export_max_projection(_build_projection_request(out, tmp_path, proj_type=proj_type))
        means.add(round(float(tifffile.imread(out).mean()), 6))
    assert len(means) == 4, "the four projection types must not collapse to one result"


def test_z_range_restricts_the_projection(tmp_path):
    """Test that proj_z_range limits which slices are projected."""
    d = tmp_path / "preprocessed" / "exp_S0"
    d.mkdir(parents=True)
    volume = np.arange(6 * 8 * 8, dtype=np.uint16).reshape(6, 8, 8)
    tifffile.imwrite(d / "exp_S0_C0_T0001.tif", volume)

    out = tmp_path / "sub.tif"
    export_max_projection(_build_projection_request(out, tmp_path, proj_type="max", proj_z_range=(0, 1)))
    assert np.allclose(tifffile.imread(out), volume[0:2].max(axis=0))
    assert tifffile.imread(out).max() < volume.max(), "the z-range was ignored"


def test_z_range_beyond_the_stack_is_rejected(tmp_path):
    """Test that a range selecting no slices fails loudly.

    An empty selection silently exported zeros for `sum` and NaNs for
    `mean`/`std` — a plausible-looking image built from nothing.
    """
    d = tmp_path / "preprocessed" / "exp_S0"
    d.mkdir(parents=True)
    tifffile.imwrite(d / "exp_S0_C0_T0001.tif", np.zeros((4, 8, 8), np.uint16))

    with pytest.raises(ValueError, match="selects no Z slices"):
        export_max_projection(
            _build_projection_request(tmp_path / "x.tif", tmp_path, proj_type="sum", proj_z_range=(10, 20))
        )


@pytest.mark.parametrize("bad", ["not-a-range", "5-", "3-1"])
def test_invalid_z_range_is_rejected(tmp_path, bad):
    """Test that a malformed range fails loudly rather than being ignored.

    Now rejected when the request is built, so the exporter never sees it and
    no source image is needed to provoke it.
    """
    with pytest.raises(ValueError, match="proj_z_range"):
        MaxProjectionExportRequest.from_params({"proj_type": "max", "proj_z_range": bad}, tmp_path / "x.tif", tmp_path)


def test_unknown_projection_type_is_rejected(tmp_path):
    """Test that an unrecognised type names the valid ones."""
    with pytest.raises(ValueError, match="proj_type is 'median'"):
        MaxProjectionExportRequest.from_params({"proj_type": "median"}, tmp_path / "x.tif", tmp_path)


# --------------------------------------------------------------------- N21
def test_missing_input_raises_instead_of_writing_nothing(tmp_path):
    """Test that an export with no input fails rather than reporting success.

    run_export used to print "Exported to: <path>" unconditionally, so an
    exporter that found no data produced a green message beside its own error
    and a path that did not exist.
    """
    with pytest.raises(FileNotFoundError, match="No preprocessed images"):
        export_max_projection(_build_projection_request(tmp_path / "out.tif", tmp_path, proj_type="max"))


def _capture_streamlit(monkeypatch):
    """Record st.success / st.error instead of rendering them."""
    from bfs2.ui.streamlit_app.pages import visualize

    calls = {"success": [], "error": []}
    monkeypatch.setattr(visualize.st, "success", lambda m: calls["success"].append(m))
    monkeypatch.setattr(visualize.st, "error", lambda m: calls["error"].append(m))

    class _Spinner:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(visualize.st, "spinner", lambda *_a, **_k: _Spinner())
    return calls


def test_no_success_when_the_exporter_writes_nothing(tmp_path, monkeypatch):
    """Test the actual behaviour, not the source text.

    An exporter that returns without writing must not produce a success
    message.
    """
    from bfs2.ui.streamlit_app.pages import visualize

    calls = _capture_streamlit(monkeypatch)
    monkeypatch.setattr(visualize, "export_max_projection", lambda *a, **k: None)

    visualize.run_export("Max Projection", "TIFF", str(tmp_path), "out", {}, tmp_path)

    assert not calls["success"], f"claimed success with no output: {calls['success']}"
    assert calls["error"], "expected an error when nothing was written"


def test_stale_output_from_an_earlier_run_is_not_success(tmp_path, monkeypatch):
    """Test that a leftover file cannot be mistaken for this run's output.

    Checking mere existence would report success for a file written by a
    previous export — the same silent-success bug this fix is about.
    """
    from bfs2.ui.streamlit_app.pages import visualize

    stale = tmp_path / "out.tiff"
    stale.write_bytes(b"from an earlier run")

    calls = _capture_streamlit(monkeypatch)
    monkeypatch.setattr(visualize, "export_max_projection", lambda *a, **k: None)

    visualize.run_export("Max Projection", "TIFF", str(tmp_path), "out", {}, tmp_path)

    assert not calls["success"], f"a stale file was reported as success: {calls['success']}"
    assert calls["error"]


def test_success_when_the_exporter_writes_the_file(tmp_path, monkeypatch):
    """Test that a real export does report success."""
    from bfs2.ui.streamlit_app.pages import visualize

    calls = _capture_streamlit(monkeypatch)

    def _write(request):
        request.output_file.write_bytes(b"real output")

    monkeypatch.setattr(visualize, "export_max_projection", _write)

    visualize.run_export("Max Projection", "TIFF", str(tmp_path), "out", {}, tmp_path)

    assert calls["success"], f"a successful export reported no success: {calls}"
    assert not calls["error"]


# --------------------------------------------------------------------- N20
def test_cache_tokens_are_not_underscore_prefixed():
    """Test that mtime tokens actually take part in the cache key.

    ``st.cache_data`` excludes leading-underscore parameters from the hash, so
    a token named ``_mtime_token`` never invalidated anything and the page kept
    serving stale tracking/feature data for the whole TTL.
    """
    import inspect
    import re

    from bfs2.ui.streamlit_app.pages import features, visualize

    # Match the PARAMETER only. A plain substring search also hits the helper
    # `dir_mtime_token`, whose name legitimately contains it.
    param = re.compile(r"def \w+\([^)]*?\b_mtime_token\b", re.S)

    for module in (visualize, features):
        source = inspect.getsource(module)
        offenders = param.findall(source)
        assert not offenders, (
            f"{module.__name__} has an underscore-prefixed cache parameter, "
            f"which st.cache_data excludes from the key: {offenders}"
        )


def test_success_detection_does_not_depend_on_the_wall_clock(tmp_path, monkeypatch):
    """Test that a file written with a BACKDATED mtime still counts as produced.

    The first version compared st_mtime_ns against time.time_ns(). On Windows
    file mtimes come from the ~15.6 ms system tick while time.time_ns() is
    high-resolution, so a file written milliseconds after the stamp can carry a
    LOWER mtime and be misread as a leftover — which reddened Test (Windows).
    Comparing against a before-snapshot instead is clock-independent.
    """
    import os
    import time

    from bfs2.ui.streamlit_app.pages import visualize

    calls = _capture_streamlit(monkeypatch)

    def _write_with_backdated_mtime(request):
        request.output_file.write_bytes(b"real output")
        # 10 s in the past: far beyond any plausible clock granularity
        past = time.time() - 10
        os.utime(request.output_file, (past, past))

    monkeypatch.setattr(visualize, "export_max_projection", _write_with_backdated_mtime)
    visualize.run_export("Max Projection", "TIFF", str(tmp_path), "out", {}, tmp_path)

    assert calls["success"], f"a freshly written file was misread as stale: {calls}"
    assert not calls["error"]


@pytest.mark.unit
def test_projection_png_is_actually_png_not_tiff(tmp_path):
    """Test that the Format selector picks the container, not just the extension.

    Every projection write went through tifffile regardless of format, so
    choosing PNG produced a file named .png containing TIFF bytes -- file(1)
    reported "TIFF image data" and imageio refused to open it. Observed on real
    data during /verify-app of this PR.
    """
    pytest.importorskip("tifffile")
    pytest.importorskip("imageio")
    import numpy as np

    from bfs2.ui.streamlit_app.pages.visualize import _write_projection_image

    out = tmp_path / "proj.png"
    _write_projection_image(out, np.arange(64, dtype=np.uint16).reshape(8, 8))

    # PNG magic number, not TIFF ("II*\x00" / "MM\x00*").
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.unit
def test_projection_tiff_still_written_by_tifffile(tmp_path):
    """Test that TIFF output is unchanged and keeps exact values."""
    tifffile = pytest.importorskip("tifffile")
    import numpy as np

    from bfs2.ui.streamlit_app.pages.visualize import _write_projection_image

    data = np.arange(64, dtype=np.uint16).reshape(8, 8) * 500
    out = tmp_path / "proj.tif"
    _write_projection_image(out, data)

    assert np.array_equal(tifffile.imread(out), data), "TIFF must preserve exact values"


@pytest.mark.unit
def test_float_projection_is_scaled_for_png_but_exact_for_tiff(tmp_path):
    """Test that float projections survive TIFF exactly and are scaled for PNG.

    mean/std/sum promote to float64, which PNG cannot hold at all.
    """
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("imageio")
    import numpy as np

    from bfs2.ui.streamlit_app.pages.visualize import _write_projection_image

    data = np.linspace(5.5, 97.4, 64, dtype=np.float64).reshape(8, 8)

    tif = tmp_path / "proj.tif"
    _write_projection_image(tif, data)
    assert np.allclose(tifffile.imread(tif), data), "TIFF must keep the float values"

    png = tmp_path / "proj.png"
    _write_projection_image(png, data)
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.unit
def test_projection_rejects_vector_formats_with_a_clear_error(tmp_path):
    """Test that SVG/PDF are refused rather than silently written as TIFF."""
    pytest.importorskip("tifffile")
    import numpy as np

    from bfs2.ui.streamlit_app.pages.visualize import _write_projection_image

    for ext in (".svg", ".pdf"):
        with pytest.raises(ValueError, match="Choose PNG or TIFF"):
            _write_projection_image(tmp_path / f"proj{ext}", np.zeros((4, 4), np.uint16))


@pytest.mark.unit
@pytest.mark.parametrize(("proj_type", "expected"), [("mean", "float32"), ("std", "float32"), ("sum", "uint32")])
def test_non_max_projections_are_narrowed_to_32_bit(tmp_path, proj_type, expected):
    """Test that promoted projections are narrowed to float32 (M08).

    numpy promotes mean/std to float64 and sum over an unsigned source to
    uint64 -- the parametrisation matters, because a float64-only narrowing
    silently missed `sum` entirely. This is a size/convention choice: float64
    TIFFs are readable; the unreadable files during /verify-app were TIFF bytes
    under a .png extension, which is M07.
    """
    tifffile = pytest.importorskip("tifffile")
    import numpy as np

    from bfs2.ui.streamlit_app.pages import visualize

    src = tmp_path / "preprocessed" / "Raw" / "s_S0"
    src.mkdir(parents=True)
    rng = np.random.default_rng(0)
    tifffile.imwrite(src / "s_C0_T0001.tif", (rng.random((6, 16, 16)) * 4000).astype(np.uint16))

    out = tmp_path / f"proj_{proj_type}.tif"
    visualize.export_max_projection(_build_projection_request(out, tmp_path, proj_type=proj_type))

    written = tifffile.imread(out)
    assert written.dtype.name == expected, f"{proj_type} wrote {written.dtype}, expected {expected}"


@pytest.mark.unit
def test_png_sum_projection_above_uint16_is_scaled_not_wrapped(tmp_path):
    """Test that out-of-range integers are rescaled rather than truncated.

    A sum projection is uint32. `astype(np.uint16)` WRAPS: two 65535 slices sum
    to 131070, which lands as 65534 -- a bright region rendered as near-black.
    Caught by the CodeRabbit CLI on this PR, in the writer added to stop exactly
    this class of silent corruption.
    """
    pytest.importorskip("tifffile")
    pytest.importorskip("imageio")
    import imageio.v3 as iio
    import numpy as np

    from bfs2.ui.streamlit_app.pages.visualize import _write_projection_image

    data = np.array([[0, 131070], [65535, 262140]], dtype=np.uint32)
    out = tmp_path / "sum.png"
    _write_projection_image(out, data)

    got = np.asarray(iio.imread(out))
    # Order must be preserved, and the largest input must map to the top of the
    # range -- not wrap to something below its neighbours.
    assert got[1, 1] == 65535, f"max value wrapped: got {got[1, 1]}"
    assert got[0, 0] < got[1, 0] < got[0, 1] < got[1, 1], f"ordering broken: {got.tolist()}"


@pytest.mark.unit
def test_max_projection_formats_are_raster_only():
    """Test that the UI does not offer containers the writer must reject."""
    from bfs2.ui.streamlit_app.pages.visualize import get_formats_for_type

    formats = get_formats_for_type("Max Projection")
    assert formats == ["PNG", "TIFF"]
    assert "SVG" not in formats and "PDF" not in formats


@pytest.mark.unit
def test_projection_type_widget_follows_the_validated_reductions(monkeypatch):
    """Test that the Projection Type picker reads PROJECTION_TYPES, not its own copy.

    The widget and the validator that accepts its value now live in different
    modules, so a second hard-coded list would let the picker offer a reduction
    ``MaxProjectionExportRequest`` refuses -- or hide one it accepts. Patching
    the constant proves the widget FOLLOWS it, rather than merely agreeing with
    it today.
    """
    import bfs2.ui.streamlit_app.pages.visualize as viz
    from bfs2.types.requests import PROJECTION_TYPES

    assert getattr(viz, "PROJECTION_TYPES", None) is PROJECTION_TYPES, (
        "the page must read the shared PROJECTION_TYPES rather than keep its own copy"
    )

    offered: dict[str, list] = {}

    def record_selectbox(label, key, options=None, default=None, **kwargs):
        offered[key] = list(options or [])
        return default

    monkeypatch.setattr(viz.sm, "selectbox", record_selectbox)
    monkeypatch.setattr(viz.sm, "text_input", lambda *a, **k: "")
    monkeypatch.setattr(viz.sm, "checkbox", lambda *a, **k: False)
    monkeypatch.setattr(viz.sm, "get", lambda *a, **k: False)
    monkeypatch.setattr(viz, "PROJECTION_TYPES", ("max", "median"))

    viz.render_max_projection_options({})

    assert offered["proj_type"] == ["max", "median"], (
        f"the picker must offer exactly the reductions the request validates; got {offered['proj_type']}"
    )


@pytest.mark.unit
def test_montage_type_widget_follows_the_validated_panel_sources(monkeypatch, tmp_path):
    """Test that the Montage Type picker reads MONTAGE_TYPES, not its own copy.

    Every value the picker offers must be one ``MontageExportRequest`` accepts:
    an unlisted montage_type collects no panels, so the export writes nothing.
    The shared-tuple assertion comes first so that a page still keeping its own
    list fails on the behaviour, not on an import.
    """
    import bfs2.ui.streamlit_app.pages.visualize as viz

    assert "MONTAGE_TYPES" in vars(viz), "the page must read the shared MONTAGE_TYPES rather than keep its own copy"

    from bfs2.types.requests import MONTAGE_TYPES

    assert viz.MONTAGE_TYPES is MONTAGE_TYPES, (
        "the page's MONTAGE_TYPES must BE the request's tuple, not a copy that agrees with it today"
    )

    offered: dict[str, list] = {}

    def record_selectbox(label, key, options=None, default=None, **kwargs):
        offered[key] = list(options or [])
        return default

    monkeypatch.setattr(viz.sm, "selectbox", record_selectbox)
    monkeypatch.setattr(viz.sm, "number_input", lambda *a, **k: 0)

    viz.render_montage_options({})

    assert offered["montage_type"], "the picker must offer the panel sources"
    for name in offered["montage_type"]:
        # Must not raise: every offered value has to build.
        MontageExportRequest.from_params({"montage_type": name}, tmp_path / "m.png", tmp_path)

    monkeypatch.setattr(viz, "MONTAGE_TYPES", ("timepoints", "mosaic"))
    viz.render_montage_options({})
    assert offered["montage_type"] == ["timepoints", "mosaic"], (
        f"the picker must follow the shared tuple; got {offered['montage_type']}"
    )


@pytest.mark.unit
def test_flat_layout_with_a_non_scene_subdir_still_finds_loose_tiffs(tmp_path):
    """Test that loose TIFFs are found when a stray directory sorts first.

    Scene selection takes the first sorted subdirectory. A flat layout that also
    holds `qc/`, `logs/` or `.ipynb_checkpoints/` therefore selected that
    directory, found no TIFF under it, and returned [] -- so the caller raised
    FileNotFoundError while TIFFs sat directly under the data dir.
    """
    from bfs2.ui.streamlit_app.pages.visualize import find_image_files

    # find_image_files only inspects paths and filenames -- it never opens a
    # file -- so empty placeholders exercise it exactly and keep this regression
    # from being skipped wherever tifffile/numpy happen to be absent.
    base = tmp_path / "preprocessed"
    base.mkdir()
    (base / ".ipynb_checkpoints").mkdir()  # sorts before any scene folder
    for t in (1, 2):
        (base / f"s_C0_T{t:04d}.tif").write_bytes(b"")

    found = find_image_files(tmp_path, "preprocessed")
    assert [f.name for f in found] == ["s_C0_T0001.tif", "s_C0_T0002.tif"]


@pytest.mark.unit
def test_export_name_with_glob_metacharacters_is_matched_literally(tmp_path, monkeypatch):
    """Test that `[` in an export name is not treated as a wildcard.

    run_export's success check globs `f"{export_name}*"`. Unescaped, the name
    `scan[01]_t` is a character class: it matches the unrelated `scan0_t.tif`
    and does NOT match the file this run actually wrote, so a real export is
    reported as "produced no output".
    """
    from bfs2.ui.streamlit_app.pages import visualize

    # `?` and `*` are ILLEGAL in Windows filenames -- a name containing one cannot
    # be created at all there (OSError 22), so the metacharacter under test has to
    # be one NTFS accepts. `[` and `]` are legal on every platform we run on.
    weird = "scan[01]_t"
    (tmp_path / "scan0_t.tif").write_bytes(b"x")  # matches the UNescaped pattern

    calls = _capture_streamlit(monkeypatch)

    def _write(request):
        request.output_file.write_bytes(b"real output")

    monkeypatch.setattr(visualize, "export_max_projection", _write)

    visualize.run_export("Max Projection", "TIFF", str(tmp_path), weird, {}, tmp_path)

    assert calls["success"], f"a literal export name was globbed as a pattern: {calls}"
    assert not calls["error"]
    assert f"{weird}.tiff" in calls["success"][0], f"wrong file reported: {calls['success']}"


# --------------------------------------------------------------- Audit B2
# Burned-in annotations: mask overlay + opacity, scale bar, track styling.

from bfs2.types.requests import TrackOverlayExportRequest  # noqa: E402
from bfs2.ui.streamlit_app.pages.visualize import (  # noqa: E402
    _annotate_projection,
    _blend_label_overlay,
    _draw_frame_annotations,
    _draw_scalebar,
    _format_frame_timestamp,
    _nice_scalebar_um,
    _track_color_map,
)


def _write_masks(root, shape=(6, 16, 16)):
    d = root / "segmented" / "exp_S0"
    d.mkdir(parents=True, exist_ok=True)
    labels = np.zeros(shape, np.uint16)
    labels[:, 2:6, 2:6] = 1
    labels[:, 9:13, 9:13] = 2
    tifffile.imwrite(d / "exp_S0_C0_T0001.tif", labels)
    return labels


def test_no_annotations_pass_projection_through_bit_exact(tmp_path):
    req = _build_projection_request(tmp_path / "p.tif", tmp_path)
    data = np.arange(64, dtype=np.uint16).reshape(8, 8)
    out = _annotate_projection(req, data)
    assert out is data


def test_scalebar_without_pixel_size_is_skipped_not_failed(tmp_path):
    req = _build_projection_request(tmp_path / "p.tif", tmp_path, export_scalebar=True)
    data = np.arange(64, dtype=np.uint16).reshape(8, 8)
    out = _annotate_projection(req, data)
    assert out is data


def test_overlay_export_writes_an_rgb_render(tmp_path):
    _write_project(tmp_path, scenes=("exp_S0",), channels=(0,), timepoints=1)
    _write_masks(tmp_path)
    out = tmp_path / "p.tif"
    export_max_projection(_build_projection_request(out, tmp_path, proj_overlay_masks=True, proj_opacity=1.0))
    written = tifffile.imread(str(out))
    assert written.ndim == 3 and written.shape[-1] == 3 and written.dtype == np.uint8
    # the two label footprints carry different colors at full opacity
    assert not np.array_equal(written[3, 3], written[10, 10])


def test_overlay_with_missing_masks_still_exports(tmp_path):
    _write_project(tmp_path, scenes=("exp_S0",), channels=(0,), timepoints=1)
    out = tmp_path / "p.tif"
    export_max_projection(_build_projection_request(out, tmp_path, proj_overlay_masks=True))
    assert out.exists()


def test_blend_label_overlay_changes_only_labeled_pixels():
    rgb = np.full((8, 8, 3), 100, np.uint8)
    labels = np.zeros((8, 8), np.int32)
    labels[2:4, 2:4] = 7
    out = _blend_label_overlay(rgb, labels, 0.5)
    assert np.array_equal(out[labels == 0], rgb[labels == 0])
    assert not np.array_equal(out[labels == 7], rgb[labels == 7])
    # zero opacity is a no-op
    assert np.array_equal(_blend_label_overlay(rgb, labels, 0.0), rgb)


@pytest.mark.parametrize(
    ("target", "expected"),
    [(37.0, 20.0), (9.0, 5.0), (100.0, 100.0), (0.4, 0.2), (2.0, 2.0)],
)
def test_nice_scalebar_lengths(target, expected):
    assert _nice_scalebar_um(target) == expected


def test_draw_scalebar_burns_white_pixels_bottom_right():
    rgb = np.zeros((80, 120, 3), np.uint8)
    out = _draw_scalebar(rgb, um_per_px=0.5)
    assert out[-12:, 60:, :].max() == 255
    assert np.array_equal(rgb, np.zeros_like(rgb)), "input must not be mutated"


def test_track_color_map_track_id_is_distinct_per_track():
    tracks = {1: [(0, 0, 1.0, 1.0)], 2: [(0, 0, 5.0, 5.0)]}
    colors = _track_color_map(tracks, "track_id")
    assert colors[1] != colors[2]


def test_track_color_map_velocity_separates_fast_from_slow():
    slow = [(t, 0, 0.0, float(t)) for t in range(5)]  # 1 px/frame
    fast = [(t, 0, 0.0, float(t * 10)) for t in range(5)]  # 10 px/frame
    colors = _track_color_map({1: slow, 2: fast}, "velocity")
    assert colors[1] != colors[2]
    # single-point track (no steps) still gets a color, deterministically
    only = _track_color_map({9: [(0, 0, 1.0, 1.0)]}, "velocity")
    assert 9 in only


def test_format_frame_timestamp_modes():
    assert _format_frame_timestamp(5, None) == "t=5"
    assert _format_frame_timestamp(10, 2.0) == "20 min"
    assert _format_frame_timestamp(45, 2.0) == "1:30 h"
    assert _format_frame_timestamp(0, 2.0) == "0 min"
    # rounding at an hour boundary must carry, never render ":60"
    assert _format_frame_timestamp(399, 0.3) == "2:00 h"  # 119.7 min
    assert _format_frame_timestamp(60, 1.0) == "1:00 h"


def test_draw_frame_annotations_burns_labels_and_timestamp():
    pytest.importorskip("PIL")
    frame = np.zeros((60, 90, 3), np.uint8)
    out = _draw_frame_annotations(frame, [("12", 30, 40)], "20 min")
    assert out.shape == frame.shape
    assert int(out.sum()) > 0
    # nothing requested -> exact passthrough
    assert _draw_frame_annotations(frame, [], None) is frame


def test_track_overlay_export_honours_ids_and_timestamp(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    import json

    import bfs2.ui.streamlit_app.pages.visualize as viz

    if not viz.HAS_IMAGEIO:
        pytest.skip("imageio not installed")
    _write_project(tmp_path, scenes=("exp_S0",), channels=(0,), timepoints=2, shape=(4, 48, 64))
    track_dir = tmp_path / "tracked" / "exp_S0_tracked"
    track_dir.mkdir(parents=True)
    tracks = {
        "tracks": [
            {"track_id": 1, "points": [{"t": 0, "y": 10, "x": 10}, {"t": 1, "y": 12, "x": 14}]},
            {"track_id": 2, "points": [{"t": 0, "y": 30, "x": 40}, {"t": 1, "y": 30, "x": 42}]},
        ]
    }
    (track_dir / "tracking_data.json").write_text(json.dumps(tracks))
    out = tmp_path / "t.gif"
    request = TrackOverlayExportRequest(
        output_file=out,
        project_root=tmp_path,
        track_color_by="velocity",
        track_show_ids=True,
        export_timestamp=True,
        frame_interval_min=2.0,
    )
    viz.export_track_overlay(request)
    assert out.exists() and out.stat().st_size > 0


def test_nice_scalebar_non_positive_target_falls_back():
    assert _nice_scalebar_um(0.0) == 1.0
    assert _nice_scalebar_um(-5.0) == 1.0


def test_scalebar_survives_a_broken_pil(monkeypatch):
    """The unlabeled bar still lands if PIL cannot be imported."""
    import sys

    monkeypatch.setitem(sys.modules, "PIL", None)
    rgb = np.zeros((80, 120, 3), np.uint8)
    out = _draw_scalebar(rgb, um_per_px=0.5)
    assert out[-12:, 60:, :].max() == 255


def test_frame_annotations_skip_without_pil(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "PIL", None)
    frame = np.zeros((20, 30, 3), np.uint8)
    out = _draw_frame_annotations(frame, [("1", 5, 5)], "t=0")
    assert out is frame


def test_build_track_overlay_frames_draws_ids_and_timestamp(tmp_path):
    """The frame builder runs without imageio and burns the requested annotations."""
    pytest.importorskip("PIL")
    from bfs2.ui.streamlit_app.pages.visualize import _build_track_overlay_frames, _track_color_map

    _write_project(tmp_path, scenes=("exp_S0",), channels=(0,), timepoints=2, shape=(4, 48, 64))
    image_files = find_image_files(tmp_path, "preprocessed")
    tracks = {
        1: [(0, 0, 10.0, 10.0), (1, 0, 12.0, 14.0)],
        2: [(0, 0, 30.0, 40.0), (1, 0, 30.0, 42.0)],
    }
    request = TrackOverlayExportRequest(
        output_file=tmp_path / "t.gif",
        project_root=tmp_path,
        track_color_by="velocity",
        track_show_ids=True,
        export_timestamp=True,
        frame_interval_min=2.0,
    )
    frames = _build_track_overlay_frames(request, tracks, _track_color_map(tracks, "velocity"), image_files, 2)
    assert len(frames) == 2
    assert all(f.dtype == np.uint8 and f.shape == (48, 64, 3) for f in frames)
    # annotations change the frames relative to a run with them off
    plain_request = TrackOverlayExportRequest(output_file=tmp_path / "t2.gif", project_root=tmp_path)
    plain = _build_track_overlay_frames(plain_request, tracks, _track_color_map(tracks, "track_id"), image_files, 2)
    assert not np.array_equal(frames[0], plain[0])
