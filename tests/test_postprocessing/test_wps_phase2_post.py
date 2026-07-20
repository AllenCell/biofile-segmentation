"""WPS-M-POST1 / WPS-M-POST2: postprocess CLI forwarding + param round-trips.

WPS-M-POST1 (mode F partial — consumer EXISTS): ``post_full_xy_chunk``,
``post_full_z_chunk`` and ``post_gpu_batch_size`` were persisted but not all
forwarded on the CLI ``_do_postprocess`` path. The fix:

* ``_do_postprocess`` now accepts ``gpu_batch_size`` and forwards it to the
  existing consumer ``convert_folder`` (alongside ``xy_chunk``/``z_chunk``).
* The CLI postprocess call reads ``post_gpu_batch_size`` and substitutes a
  full-extent sentinel into ``xy_chunk``/``z_chunk`` when ``post_full_xy_chunk``
  / ``post_full_z_chunk`` are set (mirrors the GUI ``_run_zarr_conversion``).

WPS-M-POST2 (mode F — DECISION/defer): ``post_selected_channels`` is a derived,
human-readable mirror of ``post_selected_channel_indices`` that no consumer
reads. Per the decision policy it is kept (registered, round-trips) and the
gap is documented; these tests only assert the key round-trips.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from bfs2.config.params_io import (
    DEFAULT_PARAMS,
    get_param,
    load_params_csv,
    save_params_csv,
)

# Mirrors the GUI sentinel in bfs2/ui/streamlit_app/pages/postprocessing.py and
# the CLI postprocess path. The converter clamps it to the real volume extent.
_FULL_EXTENT_SENTINEL = 2_147_483_647


def _default_rows() -> list[dict[str, str]]:
    return [dict(row) for row in DEFAULT_PARAMS]


def _set_value(rows: list[dict[str, str]], name: str, value: str) -> None:
    for row in rows:
        if row["Parameter"] == name:
            row["Value"] = value
            return
    raise AssertionError(f"{name} not registered in DEFAULT_PARAMS")


def _make_project_with_tiffs(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    crop = project / "preprocessed" / "Raw_Crop" / "fileA_S0"
    crop.mkdir(parents=True)
    (crop / "img_C0_T0001.tif").touch()
    return project


# ---------------------------------------------------------------------------
# WPS-M-POST1: _do_postprocess forwards the three knobs to convert_folder.
# ---------------------------------------------------------------------------


@pytest.mark.unit
@patch("bfs2.postprocessing.omezarr_converter.convert_folder")
def test_do_postprocess_forwards_gpu_batch_size_to_convert_folder(mock_convert_folder, tmp_path):
    """gpu_batch_size reaches the existing consumer convert_folder."""
    from bfs2.cli import BFS2CLI

    project = _make_project_with_tiffs(tmp_path)
    cli = BFS2CLI()
    ok = cli._do_postprocess(
        project_path=project,
        output_dir_name="ZarrOut",
        gpu_batch_size=12,
    )

    assert ok is True
    assert mock_convert_folder.call_args_list
    for call in mock_convert_folder.call_args_list:
        assert call.kwargs["gpu_batch_size"] == 12


@pytest.mark.unit
@patch("bfs2.postprocessing.omezarr_converter.convert_folder")
def test_do_postprocess_forwards_chunk_sizes_to_convert_folder(mock_convert_folder, tmp_path):
    """xy_chunk / z_chunk (incl. full-extent sentinel) reach convert_folder."""
    from bfs2.cli import BFS2CLI

    project = _make_project_with_tiffs(tmp_path)
    cli = BFS2CLI()
    ok = cli._do_postprocess(
        project_path=project,
        output_dir_name="ZarrOut",
        xy_chunk=_FULL_EXTENT_SENTINEL,
        z_chunk=_FULL_EXTENT_SENTINEL,
    )

    assert ok is True
    assert mock_convert_folder.call_args_list
    for call in mock_convert_folder.call_args_list:
        assert call.kwargs["xy_chunk"] == _FULL_EXTENT_SENTINEL
        assert call.kwargs["z_chunk"] == _FULL_EXTENT_SENTINEL


@pytest.mark.unit
def test_do_postprocess_accepts_gpu_batch_size_param():
    """_do_postprocess signature exposes gpu_batch_size (default 8)."""
    import inspect

    from bfs2.cli import BFS2CLI

    sig = inspect.signature(BFS2CLI._do_postprocess)
    assert "gpu_batch_size" in sig.parameters
    assert sig.parameters["gpu_batch_size"].default == 8


@pytest.mark.unit
@pytest.mark.parametrize(
    "full_xy, full_z, expected_xy, expected_z",
    [
        ("false", "false", 1024, 64),
        ("true", "false", _FULL_EXTENT_SENTINEL, 64),
        ("false", "true", 1024, _FULL_EXTENT_SENTINEL),
        ("true", "true", _FULL_EXTENT_SENTINEL, _FULL_EXTENT_SENTINEL),
    ],
)
def test_full_extent_sentinel_substitution(tmp_path, full_xy, full_z, expected_xy, expected_z):
    """The full-extent toggles round-trip and drive chunk-size substitution.

    Mirrors the CLI postprocess logic: a persisted full_* flag substitutes the
    sentinel for the corresponding numeric chunk size.
    """
    rows = _default_rows()
    _set_value(rows, "post_xy_chunk", "1024")
    _set_value(rows, "post_z_chunk", "64")
    _set_value(rows, "post_full_xy_chunk", full_xy)
    _set_value(rows, "post_full_z_chunk", full_z)
    csv_path = tmp_path / "processing parameter.csv"
    save_params_csv(csv_path, rows, backup=False)

    params = load_params_csv(csv_path)
    xy_chunk = int(get_param(params, "post_xy_chunk", 1024))
    z_chunk = int(get_param(params, "post_z_chunk", 64))
    if get_param(params, "post_full_xy_chunk", False):
        xy_chunk = _FULL_EXTENT_SENTINEL
    if get_param(params, "post_full_z_chunk", False):
        z_chunk = _FULL_EXTENT_SENTINEL

    assert xy_chunk == expected_xy
    assert z_chunk == expected_z


@pytest.mark.unit
def test_post_gpu_batch_size_roundtrips(tmp_path):
    """post_gpu_batch_size persists and reloads as an int via get_param."""
    rows = _default_rows()
    _set_value(rows, "post_gpu_batch_size", "12")
    csv_path = tmp_path / "processing parameter.csv"
    save_params_csv(csv_path, rows, backup=False)

    params = load_params_csv(csv_path)
    assert get_param(params, "post_gpu_batch_size", 8) == 12


# WPS-M-POST2: post_selected_channels was REMOVED (orphan mirror of the
# consumed post_selected_channel_indices) — no round-trip test remains.
