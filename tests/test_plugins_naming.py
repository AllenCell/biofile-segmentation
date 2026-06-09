"""Tests for shared plugin output-filename helpers (``bfs2.plugins._naming``).

Covers the channel-token injection that keeps label-free plugin TIFFs from
being dropped by the OME-Zarr converter's ``_C(\\d+)_`` channel filter, and the
nuclei-channel resolver used by track-based plugins (e.g. fluidization).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.plugins._naming import ensure_channel_token, resolve_nuclei_channel_filter


def _write_params_csv(project_root: Path, rows: list[tuple[str, str]]) -> Path:
    configs = project_root / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    csv_path = configs / "processing_parameters.csv"
    lines = ["Parameter,Value,Stage,Description"]
    for name, value in rows:
        lines.append(f"{name},{value},io,test")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path


@pytest.mark.unit
class TestEnsureChannelToken:
    def test_injects_before_timepoint_when_missing(self):
        # Channel goes before _T so it is followed by a separator (_C4_T...),
        # keeping it matchable by the converter's _C(\d+)_ regex.
        out = ensure_channel_token("exp_S0_T0100_cp_masks", "_C4_")
        assert out == "exp_S0_C4_T0100_cp_masks"
        import re

        assert re.search(r"_C(\d+)_", f"{out}.tif").group(1) == "4"

    def test_preserves_existing_token(self):
        assert ensure_channel_token("exp_S0_C2_T0001_cp_masks", "_C4_") == "exp_S0_C2_T0001_cp_masks"

    def test_trailing_token_is_detected(self):
        assert ensure_channel_token("exp_S0_T0001_C4", "_C9_") == "exp_S0_T0001_C4"

    def test_empty_filter_is_noop(self):
        assert ensure_channel_token("exp_S0_T0100_cp_masks", "") == "exp_S0_T0100_cp_masks"

    def test_bare_integer_filter_is_parsed(self):
        assert ensure_channel_token("exp_S0_T0100_cp_masks", "C3") == "exp_S0_C3_T0100_cp_masks"

    def test_bare_digit_string_filter_is_parsed(self):
        assert ensure_channel_token("exp_S0_T0100_cp_masks", "4") == "exp_S0_C4_T0100_cp_masks"

    def test_integer_filter_is_parsed(self):
        assert ensure_channel_token("exp_S0_T0100_cp_masks", 4) == "exp_S0_C4_T0100_cp_masks"

    def test_none_filter_is_noop(self):
        assert ensure_channel_token("exp_S0_T0100_cp_masks", None) == "exp_S0_T0100_cp_masks"

    def test_appends_when_no_timepoint(self):
        assert ensure_channel_token("exp_S0_cp_masks", "_C4_") == "exp_S0_cp_masks_C4"


@pytest.mark.unit
class TestResolveNucleiChannelFilter:
    def test_token_in_template_wins(self, tmp_path):
        # Even with a CSV nuclei index present, an explicit template token wins.
        _write_params_csv(tmp_path, [("lf_nuclei_channel_index", "3")])
        assert resolve_nuclei_channel_filter(tmp_path, "h2b_C1_T{t:03d}.tif") == "_C1_"

    def test_label_free_nuclei_index(self, tmp_path):
        _write_params_csv(tmp_path, [("lf_nuclei_channel_index", "3")])
        assert resolve_nuclei_channel_filter(tmp_path, None) == "_C3_"

    def test_label_free_preferred_over_fluorescence(self, tmp_path):
        _write_params_csv(
            tmp_path,
            [("lf_nuclei_channel_index", "3"), ("nuclei_channel_index", "0")],
        )
        assert resolve_nuclei_channel_filter(tmp_path, None) == "_C3_"

    def test_fluorescence_nuclei_index(self, tmp_path):
        _write_params_csv(tmp_path, [("nuclei_channel_index", "0")])
        assert resolve_nuclei_channel_filter(tmp_path, None) == "_C0_"

    def test_seg_override_used_as_last_resort(self, tmp_path):
        _write_params_csv(tmp_path, [("seg_nuclei_channel_index", "2")])
        assert resolve_nuclei_channel_filter(tmp_path, None) == "_C2_"

    def test_no_channel_returns_empty(self, tmp_path):
        _write_params_csv(tmp_path, [("voxel_xy_um", "0.1")])
        assert resolve_nuclei_channel_filter(tmp_path, None) == ""

    def test_missing_csv_returns_empty(self, tmp_path):
        assert resolve_nuclei_channel_filter(tmp_path, None) == ""

    def test_template_without_token_falls_back_to_csv(self, tmp_path):
        _write_params_csv(tmp_path, [("lf_nuclei_channel_index", "3")])
        assert resolve_nuclei_channel_filter(tmp_path, "nuclei_S0_T{t:03d}_cp_masks.tif") == "_C3_"
