"""Tests for the typed visualization-export request/result contracts.

The six Visualize-page exporters used to take an untyped ``params: dict`` of
CSV strings coerced ad hoc at each call site. These tests pin the contract that
replaced it: every range is checked when the request is built, so a bad value
cannot reach the exporter's arithmetic, and the error names the parameter, its
actual value, the valid range, and where to fix it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from bfs2.config.params_io import get_scale_factor, parse_z_range
from bfs2.types.requests import (
    PROJECTION_TYPES,
    FeatureHeatmapExportRequest,
    MaxProjectionExportRequest,
    MontageExportRequest,
    TimepointSeriesExportRequest,
    TrackOverlayExportRequest,
    VisualizationExportRequest,
    ZStackMovieExportRequest,
)
from bfs2.types.results import VisualizationExportResult

pytestmark = pytest.mark.unit

ALL_EXPORT_REQUESTS = (
    MaxProjectionExportRequest,
    ZStackMovieExportRequest,
    TrackOverlayExportRequest,
    FeatureHeatmapExportRequest,
    MontageExportRequest,
    TimepointSeriesExportRequest,
)


# --------------------------------------------------------------- base contract
@pytest.mark.parametrize("request_type", ALL_EXPORT_REQUESTS)
def test_every_export_request_extends_the_shared_base(request_type):
    """Test that all six exports share one contract, not six conventions."""
    assert issubclass(request_type, VisualizationExportRequest)
    built = request_type.from_params({}, Path("out.png"), Path.cwd())
    # BaseRequest fields the rest of the pipeline relies on.
    assert built.analysis_id and built.run_id
    assert built.export_type, "export_type must record which export this is"


def test_output_dir_is_bound_to_the_destination_file(tmp_path):
    """Test that output_dir names the directory actually written to."""
    built = MontageExportRequest(output_file=tmp_path / "sub" / "m.png", project_root=tmp_path)
    assert built.output_dir == (tmp_path / "sub").resolve()
    assert built.output_file == (tmp_path / "sub" / "m.png").resolve()


def test_a_relative_project_root_is_rejected(tmp_path, monkeypatch):
    """Test that the export requests do not opt out of BaseRequest's guard.

    ``BaseRequest`` refuses a relative ``project_root`` because anchoring one
    against the CWD is the fallback #613 removed. Resolving it inside the export
    request would silently reinstate that fallback for the six exporters, so the
    base class has to see the value as passed.
    """
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="is relative"):
        MontageExportRequest(output_file=tmp_path / "m.png", project_root=Path("project"))


def test_missing_project_root_is_rejected(tmp_path):
    """Test that project_root is required rather than silently defaulted."""
    with pytest.raises(ValueError, match="project_root is required"):
        ZStackMovieExportRequest(output_file=tmp_path / "m.gif")


def test_missing_output_file_is_rejected(tmp_path):
    """Test that the sentinel default cannot stand in for a destination.

    ``output_file`` defaults to ``Path()`` (i.e. "."), which resolves to the
    process CWD -- making ``output_dir`` the CWD's PARENT, a directory outside
    the project entirely.
    """
    with pytest.raises(ValueError, match="output_file is required"):
        MontageExportRequest(project_root=tmp_path)


def test_an_output_dir_that_does_not_contain_the_output_file_is_rejected(tmp_path):
    """Test that a supplied output_dir is refused rather than silently dropped."""
    with pytest.raises(ValueError, match="does not contain"):
        MontageExportRequest(
            output_dir=tmp_path / "elsewhere",
            output_file=tmp_path / "sub" / "m.png",
            project_root=tmp_path,
        )


def test_an_output_dir_matching_the_output_file_is_accepted(tmp_path):
    """Test that stating the derived directory explicitly is not an error."""
    built = MontageExportRequest(output_dir=tmp_path, output_file=tmp_path / "m.png", project_root=tmp_path)
    assert built.output_dir == tmp_path.resolve()
    assert built.output_file == (tmp_path / "m.png").resolve()


def test_an_output_dir_spelled_like_the_default_is_still_checked(tmp_path):
    """Test that "unset" is decided by identity, not by equality with the default.

    ``BaseRequest``'s default output_dir is ``Path("project")``. A caller who
    types that value out has passed one, so it must be checked against
    output_file like any other -- an equality test would wave it through and
    silently overwrite it.
    """
    with pytest.raises(ValueError, match="does not contain"):
        MontageExportRequest(output_dir=Path("project"), output_file=tmp_path / "m.png", project_root=tmp_path)


def test_a_built_request_survives_dataclasses_replace(tmp_path):
    """Test that refusing a mismatched output_dir does not refuse every one.

    ``export_montage`` re-dispatches a "cells" montage as "timepoints" with
    ``replace(request, montage_type=...)``, which re-runs ``__post_init__`` with
    the already-derived output_dir supplied. Rejecting any supplied output_dir,
    rather than only one that disagrees with output_file, would turn that
    fallback into a ValueError on a request the type itself built.
    """
    built = MontageExportRequest.from_params({"montage_type": "cells"}, tmp_path / "viz" / "m.png", tmp_path)

    again = replace(built, montage_type="timepoints")

    assert again.montage_type == "timepoints"
    assert again.output_file == built.output_file
    assert again.output_dir == built.output_dir


def test_a_relative_output_file_is_anchored_to_the_project_root(tmp_path, monkeypatch):
    """Test that a relative destination follows project_root, not the CWD."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    built = MontageExportRequest(output_file=Path("visualizations/m.png"), project_root=tmp_path)
    assert built.output_file == (tmp_path / "visualizations" / "m.png").resolve()
    assert built.output_dir == (tmp_path / "visualizations").resolve()


def test_string_paths_are_accepted(tmp_path):
    """Test that CSV/session values arriving as strings become Paths."""
    built = TimepointSeriesExportRequest(output_file=str(tmp_path / "s.tif"), project_root=str(tmp_path))
    assert isinstance(built.output_file, Path)
    assert isinstance(built.project_root, Path)


# ------------------------------------------------------------- max projection
def test_projection_types_are_numpy_reduction_names():
    """Test that each valid proj_type is the numpy function the exporter calls.

    numpy specifically, not ``get_array_module()``: ``export_max_projection``
    reduces a ``tifffile`` array on the CPU with ``getattr(np, proj_type)``, so
    the tuple is only correct if it names numpy attributes.
    """
    np = pytest.importorskip("numpy")
    for name in PROJECTION_TYPES:
        assert callable(getattr(np, name)), f"{name} must be a numpy reduction"


@pytest.mark.parametrize("proj_type", PROJECTION_TYPES)
def test_valid_projection_types_are_accepted(tmp_path, proj_type):
    """Test that every advertised projection type builds."""
    built = MaxProjectionExportRequest.from_params({"proj_type": proj_type}, tmp_path / "p.tif", tmp_path)
    assert built.proj_type == proj_type


def test_unknown_projection_type_names_the_valid_ones(tmp_path):
    """Test that a typo is rejected with the list of valid values."""
    with pytest.raises(ValueError) as excinfo:
        MaxProjectionExportRequest.from_params({"proj_type": "median"}, tmp_path / "p.tif", tmp_path)
    message = str(excinfo.value)
    assert "proj_type is 'median'" in message
    assert all(name in message for name in PROJECTION_TYPES), message


def test_projection_type_is_case_insensitive(tmp_path):
    """Test that 'MAX' from a spreadsheet is not read as an unknown type."""
    built = MaxProjectionExportRequest.from_params({"proj_type": "MAX"}, tmp_path / "p.tif", tmp_path)
    assert built.proj_type == "max"


def test_blank_z_range_means_the_whole_stack(tmp_path):
    """Test that an empty CSV cell projects everything, as documented."""
    built = MaxProjectionExportRequest.from_params({"proj_z_range": ""}, tmp_path / "p.tif", tmp_path)
    assert built.proj_z_range is None


def test_z_range_is_parsed_into_inclusive_indices(tmp_path):
    """Test that '10-50' becomes the (10, 50) the exporter slices with."""
    built = MaxProjectionExportRequest.from_params({"proj_z_range": " 10 - 50 "}, tmp_path / "p.tif", tmp_path)
    assert built.proj_z_range == (10, 50)


@pytest.mark.parametrize("bad", ["not-a-range", "5-", "-5", "1-2-3"])
def test_malformed_z_range_is_rejected(bad):
    """Test that text that is not a range fails loudly."""
    with pytest.raises(ValueError, match="proj_z_range"):
        parse_z_range(bad)


def test_reversed_z_range_is_rejected(tmp_path):
    """Test that an inverted range, which selects nothing, is refused."""
    with pytest.raises(ValueError, match="proj_z_range start 3 is after end 1"):
        MaxProjectionExportRequest.from_params({"proj_z_range": "3-1"}, tmp_path / "p.tif", tmp_path)


def test_negative_z_range_start_is_rejected(tmp_path):
    """Test that a negative start index cannot be constructed directly."""
    with pytest.raises(ValueError, match="proj_z_range starts at -1"):
        MaxProjectionExportRequest(output_file=tmp_path / "p.tif", project_root=tmp_path, proj_z_range=(-1, 4))


@pytest.mark.parametrize("bounds", [(0.9, 1.1), (1.5, 4.5), (3,), (1, 2, 3), (), 4])
def test_a_z_range_that_is_not_two_whole_numbers_is_rejected(tmp_path, bounds):
    """Test that a directly-passed range is checked before it is coerced.

    ``int()`` truncated (0.9, 1.1) to (0, 1) -- a different slice than asked
    for -- ignored a third endpoint, and raised a bare IndexError for a
    one-element tuple.
    """
    with pytest.raises(ValueError, match="proj_z_range is"):
        MaxProjectionExportRequest(output_file=tmp_path / "p.tif", project_root=tmp_path, proj_z_range=bounds)


# ------------------------------------------------------------- z-stack movie
@pytest.mark.parametrize("value", ["0", "0.5", "-1"])
def test_zstack_fps_below_one_is_rejected(tmp_path, value):
    """Test that a zero/fractional fps cannot reach the video writer."""
    with pytest.raises(ValueError, match="zstack_fps is"):
        ZStackMovieExportRequest.from_params({"zstack_fps": value}, tmp_path / "m.gif", tmp_path)


def test_negative_zstack_loops_is_rejected(tmp_path):
    """Test that a negative GIF loop count is rejected."""
    with pytest.raises(ValueError, match="zstack_loops is -2"):
        ZStackMovieExportRequest.from_params({"zstack_loops": "-2"}, tmp_path / "m.gif", tmp_path)


@pytest.mark.parametrize(
    ("cell", "expected"),
    [("2x", 2.0), ("0.5x", 0.5), ("", 1.0), ("junk", 1.0), ("2", 2.0), ("2X", 2.0), ("2x3", 1.0), ("x2", 1.0)],
)
def test_export_scale_cell_is_parsed(cell, expected):
    """Test the '2x' -> 2.0 conversion the movie exporter resizes frames with.

    Only a trailing suffix is a suffix: stripping every "x" read "2x3" as a 23x
    resize and "x2" as 2x, from cells that are not scales at all.
    """
    assert get_scale_factor(cell) == pytest.approx(expected)


@pytest.mark.parametrize("cell", ["nan", "inf", "-inf", "infx"])
def test_a_non_finite_scale_cell_falls_back_to_the_default(cell):
    """Test that "nan"/"inf" are treated as junk, not as a resize factor.

    ``float`` accepts both without raising, and neither fails an
    ``export_scale > 0`` check -- so an unguarded value reaches the frame
    resize, where it is not a size at all.
    """
    assert get_scale_factor(cell) == pytest.approx(1.0)


def test_zero_export_scale_is_rejected(tmp_path):
    """Test that a scale of 0, which zooms every frame to nothing, is refused."""
    with pytest.raises(ValueError, match="export_scale is 0"):
        ZStackMovieExportRequest.from_params({"export_scale": "0x"}, tmp_path / "m.gif", tmp_path)


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), True, "1x", None])
def test_a_scale_that_is_not_a_positive_number_is_rejected(tmp_path, scale):
    """Test that a bad scale passed straight to the constructor is refused.

    ``get_scale_factor`` only guards the CSV path. Directly, "1x" used to raise
    TypeError out of ``math.isfinite`` instead of the actionable message, and
    ``True`` was accepted as a scale of 1.
    """
    with pytest.raises(ValueError, match="export_scale is"):
        ZStackMovieExportRequest(output_file=tmp_path / "m.gif", project_root=tmp_path, export_scale=scale)


def test_zstack_bounce_reads_a_boolean_cell(tmp_path):
    """Test that a CSV boolean survives the coercion."""
    built = ZStackMovieExportRequest.from_params({"zstack_bounce": "true"}, tmp_path / "m.gif", tmp_path)
    assert built.zstack_bounce is True


# ------------------------------------------------------------- track overlay
@pytest.mark.parametrize("value", ["0", "-4"])
def test_track_fps_below_one_is_rejected(tmp_path, value):
    """Test that a non-positive playback rate is rejected."""
    with pytest.raises(ValueError, match="track_fps is"):
        TrackOverlayExportRequest.from_params({"track_fps": value}, tmp_path / "t.gif", tmp_path)


def test_negative_track_tail_is_rejected(tmp_path):
    """Test that a negative trail length, which selects no points, is refused."""
    with pytest.raises(ValueError, match="track_tail is -1"):
        TrackOverlayExportRequest.from_params({"track_tail": "-1"}, tmp_path / "t.gif", tmp_path)


def test_zero_track_tail_is_allowed(tmp_path):
    """Test that 0 stays legal: it means draw the marker with no trail."""
    built = TrackOverlayExportRequest.from_params({"track_tail": "0"}, tmp_path / "t.gif", tmp_path)
    assert built.track_tail == 0


# ------------------------------------------------------------ feature heatmap
def test_blank_heatmap_colormap_is_rejected(tmp_path):
    """Test that an empty cmap is refused, and the message names the real cause.

    ``get_param`` returns the default for a blank cell, so ``from_params`` can
    never yield an empty cmap: only a direct construction can. The message must
    not send the user to a CSV cell that cannot produce this error.
    """
    with pytest.raises(ValueError) as excinfo:
        FeatureHeatmapExportRequest(output_file=tmp_path / "h.png", project_root=tmp_path, heatmap_cmap="")
    message = str(excinfo.value)
    assert "heatmap_cmap is empty" in message
    assert "processing_parameters.csv" not in message, (
        f"a blank CSV cell cannot cause this, so the message must not point at the CSV; got {message!r}"
    )


def test_heatmap_defaults_survive_blank_csv_cells(tmp_path):
    """Test that cleared cells fall back to the documented defaults."""
    built = FeatureHeatmapExportRequest.from_params(
        {"heatmap_feature": "", "heatmap_cmap": "", "heatmap_normalize": ""}, tmp_path / "h.png", tmp_path
    )
    assert built.heatmap_cmap == "viridis"
    assert built.heatmap_normalize is True
    assert built.heatmap_feature == ""


# ------------------------------------------------------------------- montage
def test_montage_defaults_match_the_widgets(tmp_path):
    """Test that an empty CSV yields the values the UI shows."""
    built = MontageExportRequest.from_params({}, tmp_path / "m.png", tmp_path)
    assert (built.montage_cols, built.montage_spacing, built.montage_type) == (4, 5, "timepoints")


def test_unknown_montage_type_names_the_valid_ones(tmp_path):
    """Test that a panel source the exporter has no branch for is rejected.

    ``export_montage`` collects panels per montage_type; an unlisted value
    matches no branch, so it collects nothing and the export writes no file
    while the run still looks like it did something.
    """
    with pytest.raises(ValueError) as excinfo:
        MontageExportRequest.from_params({"montage_type": "mosaic"}, tmp_path / "m.png", tmp_path)
    message = str(excinfo.value)
    assert "montage_type is 'mosaic'" in message
    assert all(name in message for name in ("timepoints", "z_slices", "channels", "cells")), message


def test_montage_type_is_case_insensitive(tmp_path):
    """Test that 'Timepoints' from a spreadsheet is not read as an unknown type."""
    built = MontageExportRequest.from_params({"montage_type": "Timepoints"}, tmp_path / "m.png", tmp_path)
    assert built.montage_type == "timepoints"


def test_zero_montage_spacing_is_allowed(tmp_path):
    """Test that 0 stays legal: it means panels butt together."""
    built = MontageExportRequest.from_params({"montage_spacing": "0"}, tmp_path / "m.png", tmp_path)
    assert built.montage_spacing == 0


# ----------------------------------------------------------- timepoint series
def test_zero_series_num_means_all_frames(tmp_path):
    """Test that 0 stays legal: it is the documented 'export all' value."""
    built = TimepointSeriesExportRequest.from_params({"series_num": "0"}, tmp_path / "s.tif", tmp_path)
    assert built.series_num == 0


# -------------------------------------------- fractional whole-number cells
#: Every whole-number export parameter, with the request that reads it.
WHOLE_NUMBER_PARAMS = (
    (ZStackMovieExportRequest, "zstack_fps"),
    (ZStackMovieExportRequest, "zstack_loops"),
    (TrackOverlayExportRequest, "track_fps"),
    (TrackOverlayExportRequest, "track_tail"),
    (MontageExportRequest, "montage_cols"),
    (MontageExportRequest, "montage_spacing"),
    (TimepointSeriesExportRequest, "series_step"),
    (TimepointSeriesExportRequest, "series_num"),
)


@pytest.mark.parametrize(("request_type", "name"), WHOLE_NUMBER_PARAMS)
@pytest.mark.parametrize("raw", ["-0.5", "1.5", "0.5"])
def test_a_fractional_cell_is_rejected_with_the_value_the_user_typed(tmp_path, request_type, name, raw):
    """Test that a fractional CSV cell is refused before it is truncated.

    ``get_param`` coerces ints with ``int(float(val))``, which truncates TOWARD
    ZERO, so the coerced value passes the lower-bound check while meaning
    something else: "-0.5" becomes 0, which reads as "export ALL frames"
    (series_num) or "no gap" (montage_spacing), and "1.5" becomes a one-column
    montage. Checking only the coerced value cannot see any of that, so the raw
    cell is checked in ``from_params`` and the message quotes what was typed.
    """
    with pytest.raises(ValueError) as excinfo:
        request_type.from_params({name: raw}, tmp_path / "out.png", tmp_path)

    message = str(excinfo.value)
    assert f"{name} is {raw!r}" in message, f"Error must quote the raw value the user typed; got {message!r}."
    assert "whole number" in message, f"Error must say a whole number is required; got {message!r}."
    assert "processing_parameters.csv" in message, f"Error must say where to fix it; got {message!r}."


@pytest.mark.parametrize(("request_type", "name"), WHOLE_NUMBER_PARAMS)
@pytest.mark.parametrize("value", [1.5, True])
def test_a_non_integer_value_is_rejected_on_direct_construction(tmp_path, request_type, name, value):
    """Test that the whole-number rule holds on the path that skips from_params.

    A value passed straight to the constructor never meets ``_int_param``'s
    raw-cell check, so a fractional montage_cols would reach the grid
    arithmetic as a float -- and ``True`` is an int in Python but not a count.
    """
    with pytest.raises(ValueError, match="whole number"):
        request_type(output_file=tmp_path / "out.png", project_root=tmp_path, **{name: value})


@pytest.mark.parametrize(("request_type", "name"), WHOLE_NUMBER_PARAMS)
def test_a_whole_number_written_as_a_float_is_still_accepted(tmp_path, request_type, name):
    """Test that a spreadsheet round-trip ("4.0") is not mistaken for a fraction.

    Excel and pandas both write whole numbers back as "4.0"; rejecting every
    cell containing a dot would break every CSV that has been opened once.
    """
    built = request_type.from_params({name: "4.0"}, tmp_path / "out.png", tmp_path)
    assert getattr(built, name) == 4


# -------------------------------------------------------------------- result
def test_export_result_serializes_its_outputs(tmp_path):
    """Test that the result carries the produced files through to_dict."""
    result = VisualizationExportResult(
        analysis_id="a1",
        run_id="r1",
        export_type="Montage",
        output_dir=tmp_path,
        output_files=[tmp_path / "m.png"],
        duration_seconds=1.25,
    )
    as_dict = result.to_dict()
    assert as_dict["export_type"] == "Montage"
    assert as_dict["output_dir"] == str(tmp_path)
    assert as_dict["output_files"] == [str(tmp_path / "m.png")]
    assert as_dict["success"] is True and as_dict["analysis_id"] == "a1"


def test_failed_export_result_reports_no_files():
    """Test that a failure serializes as unsuccessful with an empty file list."""
    result = VisualizationExportResult(success=False, error_message="montage_cols is 0", export_type="Montage")
    as_dict = result.to_dict()
    assert as_dict["success"] is False
    assert as_dict["output_files"] == []
    assert as_dict["output_dir"] is None
    assert result.is_success() is False


# --------------------------------------------------------------------------- #
# Audit B2 — burned-in annotation and track-styling fields
# --------------------------------------------------------------------------- #


def test_projection_overlay_and_scalebar_fields_parse_from_params(tmp_path):
    built = MaxProjectionExportRequest.from_params(
        {"proj_overlay_masks": "True", "proj_opacity": "0.5", "export_scalebar": "True", "voxel_xy_um": "0.65"},
        tmp_path / "p.tif",
        tmp_path,
    )
    assert built.proj_overlay_masks is True
    assert built.proj_opacity == 0.5
    assert built.export_scalebar is True
    assert built.scalebar_um_per_px == 0.65


def test_scalebar_pixel_size_falls_back_to_the_alias_then_none(tmp_path):
    built = MaxProjectionExportRequest.from_params(
        {"voxel_xy_um": "", "pixel_size_xy": "0.108"}, tmp_path / "p.tif", tmp_path
    )
    assert built.scalebar_um_per_px == 0.108
    built = MaxProjectionExportRequest.from_params(
        {"voxel_xy_um": "abc", "pixel_size_xy": "-1"}, tmp_path / "p.tif", tmp_path
    )
    assert built.scalebar_um_per_px is None


@pytest.mark.parametrize("opacity", [-0.1, 1.5])
def test_out_of_range_opacity_is_rejected(tmp_path, opacity):
    with pytest.raises(ValueError, match="proj_opacity"):
        MaxProjectionExportRequest(output_file=tmp_path / "p.tif", project_root=tmp_path, proj_opacity=opacity)


def test_non_positive_pixel_size_is_rejected_on_direct_construction(tmp_path):
    with pytest.raises(ValueError, match="scalebar_um_per_px"):
        MaxProjectionExportRequest(output_file=tmp_path / "p.tif", project_root=tmp_path, scalebar_um_per_px=0.0)


def test_track_styling_fields_parse_from_params(tmp_path):
    built = TrackOverlayExportRequest.from_params(
        {
            "track_color_by": "velocity",
            "track_show_ids": "True",
            "export_timestamp": "True",
            "frame_interval_min": "2.5",
        },
        tmp_path / "t.mp4",
        tmp_path,
    )
    assert built.track_color_by == "velocity"
    assert built.track_show_ids is True
    assert built.export_timestamp is True
    assert built.frame_interval_min == 2.5


@pytest.mark.parametrize("legacy", ["class", "custom", "", "  "])
def test_retired_color_modes_read_as_the_default(tmp_path, legacy):
    """Old CSVs may carry modes that never had a data source; don't fail the export."""
    built = TrackOverlayExportRequest.from_params({"track_color_by": legacy}, tmp_path / "t.mp4", tmp_path)
    assert built.track_color_by == "track_id"


def test_unknown_color_mode_is_rejected_on_direct_construction(tmp_path):
    with pytest.raises(ValueError, match="track_color_by"):
        TrackOverlayExportRequest(output_file=tmp_path / "t.mp4", project_root=tmp_path, track_color_by="class")


def test_blank_or_non_positive_interval_labels_frames_by_index(tmp_path):
    for cell in ("", "0", "-3", "nan"):
        built = TrackOverlayExportRequest.from_params({"frame_interval_min": cell}, tmp_path / "t.mp4", tmp_path)
        assert built.frame_interval_min is None
    with pytest.raises(ValueError, match="frame_interval_min"):
        TrackOverlayExportRequest(output_file=tmp_path / "t.mp4", project_root=tmp_path, frame_interval_min=-1.0)
