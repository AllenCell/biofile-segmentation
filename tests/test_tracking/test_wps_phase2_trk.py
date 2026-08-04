"""WPS Phase-2 tracking key-alignment regression tests (M-TRK2/3/4).

Covers the SAFE key alignments wired in this change:

* M-TRK2 - ``track_search_radius`` "auto" sentinel vs a numeric pixel value must
  survive the CSV -> adapter path and the migration heal.
* M-TRK3 - ``track_debug`` (canonical UI key) must reach the orchestrator's
  ``debug_mode`` consumer.
* M-TRK4 - ``track_gap_closing`` / ``track_max_gap`` (UI keys) must reach the
  orchestrator's un-prefixed ``gap_closing`` / ``max_gap_length`` consumers.
"""

from __future__ import annotations

from pathlib import Path
from typing import get_args, get_type_hints
from unittest.mock import MagicMock, patch

import pytest

from bfs2.adapters.params_adapter import _resolve_search_radius_param, params_to_tracking_request
from bfs2.config.params_io import get_param, load_params_csv, migrate_params_csv, save_params_csv
from bfs2.types.requests import TrackingRequest

# --------------------------------------------------------------------------- #
# M-TRK2 - track_search_radius "auto" sentinel vs numeric
# --------------------------------------------------------------------------- #


@pytest.mark.unit
class TestSearchRadiusSentinel:
    def test_resolve_keeps_auto_sentinel(self) -> None:
        assert _resolve_search_radius_param("auto") == "auto"

    def test_resolve_uppercases_normalize_to_auto(self) -> None:
        assert _resolve_search_radius_param("AUTO") == "auto"

    def test_resolve_blank_is_auto(self) -> None:
        assert _resolve_search_radius_param("") == "auto"

    def test_resolve_none_is_auto(self) -> None:
        assert _resolve_search_radius_param(None) == "auto"

    def test_resolve_numeric_string_to_float(self) -> None:
        assert _resolve_search_radius_param("42.5") == 42.5

    def test_resolve_numeric_value_to_float(self) -> None:
        assert _resolve_search_radius_param(30) == 30.0

    def test_resolve_garbage_falls_back_to_auto(self) -> None:
        assert _resolve_search_radius_param("not-a-number") == "auto"

    def test_tracking_request_annotation_allows_auto_sentinel(self) -> None:
        """The declared type must admit the "auto" sentinel the adapter assigns.

        ``search_radius`` was annotated ``float`` while ``_resolve_search_radius_param``
        returns ``float | str``; only ``disable_error_code = arg-type`` hid the mypy
        error. Keep the annotation and the sentinel contract in sync.
        """
        annotation = get_type_hints(TrackingRequest)["search_radius"]
        assert set(get_args(annotation)) == {float, str}

    def test_adapter_preserves_auto(self, tmp_path: Path) -> None:
        """CSV "auto" must NOT be coerced to the 50.0 numeric default."""
        request = params_to_tracking_request(
            {"track_search_radius": "auto"},
            masks_dir=tmp_path / "masks",
            output_dir=tmp_path / "out",
        )
        assert request.search_radius == "auto"

    def test_adapter_preserves_numeric(self, tmp_path: Path) -> None:
        request = params_to_tracking_request(
            {"track_search_radius": "37.5"},
            masks_dir=tmp_path / "masks",
            output_dir=tmp_path / "out",
        )
        assert request.search_radius == 37.5

    def test_adapter_missing_defaults_to_auto(self, tmp_path: Path) -> None:
        request = params_to_tracking_request(
            {},
            masks_dir=tmp_path / "masks",
            output_dir=tmp_path / "out",
        )
        assert request.search_radius == "auto"

    def test_migration_normalizes_sentinel_case(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "p.csv"
        save_params_csv(
            csv_path,
            [{"Parameter": "track_search_radius", "Value": "Auto", "Stage": "track", "Description": ""}],
            backup=False,
        )
        migrate_params_csv(csv_path)
        loaded = load_params_csv(csv_path)
        assert loaded["track_search_radius"] == "auto"

    def test_migration_heals_blank_to_auto(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "p.csv"
        save_params_csv(
            csv_path,
            [{"Parameter": "track_search_radius", "Value": "", "Stage": "track", "Description": ""}],
            backup=False,
        )
        migrate_params_csv(csv_path)
        loaded = load_params_csv(csv_path)
        assert loaded["track_search_radius"] == "auto"

    def test_migration_passes_numeric_through(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "p.csv"
        save_params_csv(
            csv_path,
            [{"Parameter": "track_search_radius", "Value": "25", "Stage": "track", "Description": ""}],
            backup=False,
        )
        migrate_params_csv(csv_path)
        loaded = load_params_csv(csv_path)
        assert loaded["track_search_radius"] == "25"

    def test_roundtrip_auto_via_adapter(self, tmp_path: Path) -> None:
        """CSV -> reload -> adapter must end with the "auto" sentinel intact."""
        csv_path = tmp_path / "p.csv"
        save_params_csv(
            csv_path,
            [{"Parameter": "track_search_radius", "Value": "auto", "Stage": "track", "Description": ""}],
            backup=False,
        )
        params = load_params_csv(csv_path)
        # SAFE read with a string default keeps the sentinel (mirrors the adapter).
        assert get_param(params, "track_search_radius", "auto") == "auto"
        request = params_to_tracking_request(params, masks_dir=tmp_path, output_dir=tmp_path)
        assert request.search_radius == "auto"


# --------------------------------------------------------------------------- #
# Shared orchestrator harness
# --------------------------------------------------------------------------- #


def _run_group(tmp_path: Path, extra_params: dict) -> tuple[MagicMock, MagicMock]:
    """Run ``process_position_group`` with NucleusTracker + load_single_mask mocked.

    A single (file, timepoint) entry is supplied so the file loop runs once;
    ``load_single_mask`` is mocked to return ``None`` (skip after capturing the
    forwarded ``debug_mode``), and ``NucleusTracker`` is mocked so its
    constructor kwargs (``enable_gap_closing`` / ``max_gap_length``) are captured
    without touching the GPU.
    """
    from bfs2.tracking.orchestrator import process_position_group

    params = {
        "use_gpu": False,
        "write_outputs": False,
        "search_radius": 20.0,
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        **extra_params,
    }
    tracker_cls = MagicMock(name="NucleusTracker")
    load_mask = MagicMock(name="load_single_mask", return_value=None)
    with (
        patch("bfs2.tracking.orchestrator.NucleusTracker", tracker_cls),
        patch("bfs2.tracking.orchestrator.load_single_mask", load_mask),
    ):
        process_position_group(
            position_key=("pos1", "C0"),
            file_list=[("T000.tif", 0)],
            output_dir=tmp_path,
            params=params,
            gpu_device=None,
        )
    return tracker_cls, load_mask


# --------------------------------------------------------------------------- #
# M-TRK3 - track_debug -> debug_mode
# --------------------------------------------------------------------------- #


@pytest.mark.unit
class TestTrackDebugAlias:
    def test_track_debug_true_reaches_consumer(self, tmp_path: Path) -> None:
        _, load_mask = _run_group(tmp_path, {"track_debug": "true"})
        assert load_mask.call_args.kwargs["debug_mode"] is True

    def test_track_debug_false_string_is_false(self, tmp_path: Path) -> None:
        _, load_mask = _run_group(tmp_path, {"track_debug": "false"})
        assert load_mask.call_args.kwargs["debug_mode"] is False

    def test_unprefixed_debug_mode_wins_over_alias(self, tmp_path: Path) -> None:
        # When both keys are present, the request-derived `debug_mode` takes
        # precedence (alias is only a fallback).
        _, load_mask = _run_group(tmp_path, {"debug_mode": True, "track_debug": "false"})
        assert load_mask.call_args.kwargs["debug_mode"] is True

    def test_default_debug_mode_is_false(self, tmp_path: Path) -> None:
        _, load_mask = _run_group(tmp_path, {})
        assert load_mask.call_args.kwargs["debug_mode"] is False


# --------------------------------------------------------------------------- #
# M-TRK4 - track_gap_closing / track_max_gap -> gap_closing / max_gap_length
# --------------------------------------------------------------------------- #


@pytest.mark.unit
class TestTrackGapAliases:
    def test_track_gap_closing_false_reaches_consumer(self, tmp_path: Path) -> None:
        tracker_cls, _ = _run_group(tmp_path, {"track_gap_closing": "false"})
        assert tracker_cls.call_args.kwargs["enable_gap_closing"] is False

    def test_track_gap_closing_true_reaches_consumer(self, tmp_path: Path) -> None:
        tracker_cls, _ = _run_group(tmp_path, {"track_gap_closing": "true"})
        assert tracker_cls.call_args.kwargs["enable_gap_closing"] is True

    def test_track_max_gap_reaches_consumer(self, tmp_path: Path) -> None:
        tracker_cls, _ = _run_group(tmp_path, {"track_max_gap": "7"})
        assert tracker_cls.call_args.kwargs["max_gap_length"] == 7

    def test_gap_frames_takes_precedence_over_track_max_gap(self, tmp_path: Path) -> None:
        # The request-derived `gap_frames` (forwarded by api.py base_params) wins
        # over the `track_max_gap` alias when both are present.
        tracker_cls, _ = _run_group(tmp_path, {"gap_frames": "4", "track_max_gap": "9"})
        assert tracker_cls.call_args.kwargs["max_gap_length"] == 4

    def test_unprefixed_gap_closing_wins_over_alias(self, tmp_path: Path) -> None:
        tracker_cls, _ = _run_group(tmp_path, {"gap_closing": False, "track_gap_closing": "true"})
        assert tracker_cls.call_args.kwargs["enable_gap_closing"] is False

    def test_default_max_gap_length(self, tmp_path: Path) -> None:
        tracker_cls, _ = _run_group(tmp_path, {})
        assert tracker_cls.call_args.kwargs["max_gap_length"] == 3

    def test_default_gap_closing_enabled(self, tmp_path: Path) -> None:
        tracker_cls, _ = _run_group(tmp_path, {})
        assert tracker_cls.call_args.kwargs["enable_gap_closing"] is True
