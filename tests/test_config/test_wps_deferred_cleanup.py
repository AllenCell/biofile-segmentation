"""WPS deferred-item config/registry/collector cleanup tests.

Covers the config-side of the approved deferred plans:

* WPS-H7 — ``track_min_length`` registry/CSV default flipped ``3 -> 1`` so the
  hard track-length gate is no-op by default (opt-in wiring). The ``track_*``
  CSV<->registry parity invariant (asserted independently by
  ``test_cli.TestCLIParameterParsing.test_tracking_params_csv_matches_gui_defaults``)
  must still hold.
* WPS-M-SEG1 — dead/orphan segmentation keys removed from the registry and the
  segment collector: ``seg_roi_timeout``, ``seg_skip_roi_if_slow``,
  ``seg_roi_temporal_smoothing``, ``seg_roi_smoothing_window``,
  ``seg_write_async``, ``seg_io_max_workers``, ``seg_resize_method``,
  ``seg_merged_min_volume``, ``seg_merged_max_volume``,
  ``seg_merged_reseg_method``, and the orphan ``seg_merged_threshold`` (a
  no-consumer near-duplicate of the wired ``seg_merged_volume_threshold``).
  ``seg_gpu_roi`` and ``seg_use_gpu_filtering`` are WIRED and stay registered.
* WPS-M-PIPE2 — the 3 ``pipeline_postprocess_*`` dup sub-flags and the 8
  ``batch_*`` keys removed from the registry.
* WPS-cleanups — ``zatt_boost_only``, ``post_selected_channels``,
  ``blackref_auto_detect``, the 8 ``zatt_*`` L-DEAD1 orphans, and
  ``denoise_save_raw`` removed from the registry and the relevant collectors.
  ``denoise_shard_min_tp`` (runner-only, unregistered) is untouched.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.ui.streamlit_app import widget_collectors

_PARAM_NAMES = {p["Parameter"] for p in DEFAULT_PARAMS}
_PARAM_BY_NAME = {p["Parameter"]: p for p in DEFAULT_PARAMS}


# Keys removed from the registry entirely.
_REMOVED_REGISTRY_KEYS = [
    # WPS-cleanups (preprocess)
    "zatt_boost_only",
    "blackref_auto_detect",
    "zatt_nz_samples",
    "zatt_full_xy_stride",
    "zatt_z_apply_chunk",
    "zatt_safety_headroom",
    "zatt_snr_lo_q",
    "zatt_snr_hi_q",
    "zatt_read_memmap",
    "zatt_tiff_compress",
    "denoise_save_raw",
    # WPS-cleanups (postprocess)
    "post_selected_channels",
    # WPS-M-SEG1 (segmentation removals)
    "seg_roi_timeout",
    "seg_skip_roi_if_slow",
    "seg_roi_temporal_smoothing",
    "seg_roi_smoothing_window",
    "seg_write_async",
    "seg_io_max_workers",
    "seg_resize_method",
    "seg_merged_min_volume",
    "seg_merged_max_volume",
    "seg_merged_reseg_method",
    "seg_merged_threshold",
    # WPS-M-PIPE2 (pipeline postprocess dup sub-flags + batch tab)
    "pipeline_postprocess_convert",
    "pipeline_postprocess_network_copy",
    "pipeline_postprocess_manifest",
    "batch_parallel_mode",
    "batch_max_workers",
    "batch_gpu_per_worker",
    "batch_on_error",
    "batch_max_retries",
    "batch_save_logs",
    "batch_output_structure",
    "batch_consolidate_features",
]

# Keys that must SURVIVE (wired or otherwise canonical) — guards against an
# over-broad delete catching a near-named neighbor.
_KEPT_REGISTRY_KEYS = [
    "seg_gpu_roi",  # WIRED (M-SEG1 group A)
    "seg_use_gpu_filtering",  # WIRED (M-SEG1 group F)
    "seg_merged_volume_threshold",  # consumed merge threshold
    "zatt_stream_write",  # neighbor of the removed zatt orphans
    "post_selected_channel_indices",  # canonical channel selection
    "blackref_nd2_pattern",  # neighbor of blackref_auto_detect
    "track_max_length",  # neighbor track filter (no-op default 0)
]


class _FakeSessionState(dict):
    """Minimal stand-in for streamlit's SessionStateProxy (dict-like)."""


def _collect(collector_name: str, session: dict) -> dict[str, str]:
    fake = _FakeSessionState(session)
    fake.setdefault("params", {})
    with patch.object(widget_collectors, "st", MagicMock(session_state=fake)):
        return getattr(widget_collectors, collector_name)()


# ---------------------------------------------------------------------------
# WPS-H7 — track_min_length default 3 -> 1
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTrackMinLengthDefault:
    def test_registry_default_is_one(self) -> None:
        assert _PARAM_BY_NAME["track_min_length"]["Value"] == "1"

    def test_registry_stage_is_track(self) -> None:
        assert _PARAM_BY_NAME["track_min_length"]["Stage"] == "track"

    def test_csv_default_is_one(self) -> None:
        from pathlib import Path

        csv_path = Path(__file__).resolve().parents[2] / "bfs2/config/processing_parameters.csv"
        rows = csv_path.read_text(encoding="utf-8").splitlines()
        match = [r for r in rows if r.startswith("track_min_length,")]
        assert len(match) == 1
        assert match[0].split(",")[1] == "1"

    def test_track_csv_registry_parity_holds(self) -> None:
        """Every track_* row matches (value+stage) between CSV and registry.

        Mirrors the invariant locked by
        ``test_cli.test_tracking_params_csv_matches_gui_defaults`` but kept here
        so a value/stage drift on the H7 default surfaces in the config suite.
        """
        import csv
        from pathlib import Path

        csv_path = Path(__file__).resolve().parents[2] / "bfs2/config/processing_parameters.csv"
        with csv_path.open(encoding="utf-8", newline="") as handle:
            csv_track = {
                row["Parameter"]: (row["Value"], row["Stage"])
                for row in csv.DictReader(handle)
                if row["Parameter"].startswith("track_")
            }
        registry_track = {
            p["Parameter"]: (p["Value"], p["Stage"]) for p in DEFAULT_PARAMS if p["Parameter"].startswith("track_")
        }
        assert csv_track == registry_track


# ---------------------------------------------------------------------------
# Registry removals (all deferred-cleanup keys)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRegistryRemovals:
    @pytest.mark.parametrize("key", _REMOVED_REGISTRY_KEYS)
    def test_removed_key_absent_from_registry(self, key: str) -> None:
        assert key not in _PARAM_NAMES

    @pytest.mark.parametrize("key", _KEPT_REGISTRY_KEYS)
    def test_kept_key_present_in_registry(self, key: str) -> None:
        assert key in _PARAM_NAMES

    def test_denoise_shard_min_tp_stays_unregistered(self) -> None:
        # runner-only key; never added to the registry, must not appear now.
        assert "denoise_shard_min_tp" not in _PARAM_NAMES


# ---------------------------------------------------------------------------
# Collector removals — keys must not be emitted even when seeded in session
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSegmentCollectorRemovals:
    _SEG_REMOVED = [
        "seg_roi_timeout",
        "seg_skip_roi_if_slow",
        "seg_roi_temporal_smoothing",
        "seg_roi_smoothing_window",
        "seg_write_async",
        "seg_io_max_workers",
        "seg_resize_method",
        "seg_merged_min_volume",
        "seg_merged_max_volume",
        "seg_merged_reseg_method",
        "seg_merged_threshold",
    ]

    def test_removed_keys_not_emitted(self) -> None:
        session = dict.fromkeys(self._SEG_REMOVED, "X")
        emitted = _collect("collect_segment_widgets", session)
        for key in self._SEG_REMOVED:
            assert key not in emitted

    def test_wired_keys_still_emitted(self) -> None:
        session = {"seg_gpu_roi": "false", "seg_use_gpu_filtering": "false"}
        emitted = _collect("collect_segment_widgets", session)
        assert emitted.get("seg_gpu_roi") == "false"
        assert emitted.get("seg_use_gpu_filtering") == "false"

    def test_consumed_merge_threshold_still_emitted(self) -> None:
        session = {"seg_merged_volume_threshold": "3.5"}
        emitted = _collect("collect_segment_widgets", session)
        assert emitted.get("seg_merged_volume_threshold") == "3.5"


@pytest.mark.unit
class TestPreprocessCollectorRemovals:
    _PRE_REMOVED = [
        "zatt_boost_only",
        "blackref_auto_detect",
        "zatt_nz_samples",
        "zatt_full_xy_stride",
        "zatt_z_apply_chunk",
        "zatt_safety_headroom",
        "zatt_snr_lo_q",
        "zatt_snr_hi_q",
        "zatt_read_memmap",
        "zatt_tiff_compress",
        "denoise_save_raw",
    ]

    def test_removed_keys_not_emitted(self) -> None:
        session = dict.fromkeys(self._PRE_REMOVED, "X")
        emitted = _collect("collect_preprocess_widgets", session)
        for key in self._PRE_REMOVED:
            assert key not in emitted

    def test_neighbor_key_still_emitted(self) -> None:
        session = {"zatt_stream_write": "true"}
        emitted = _collect("collect_preprocess_widgets", session)
        assert emitted.get("zatt_stream_write") == "true"


@pytest.mark.unit
class TestPostprocessCollectorRemovals:
    def test_post_selected_channels_not_emitted(self) -> None:
        session = {
            "post_selected_channels": "DNA,Membrane",
            "post_selected_channel_indices": "0,1",
        }
        emitted = _collect("collect_postprocessing_widgets", session)
        assert "post_selected_channels" not in emitted
        # canonical replacement survives
        assert emitted.get("post_selected_channel_indices") == "0,1"
