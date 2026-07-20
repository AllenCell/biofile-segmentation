"""Unit tests for WPS Phase-2 (MEDIUM) registry + migration fixes.

Foundation2 owns the registry (``bfs2/config/_default_params.py``) and the
migration heals (``bfs2/config/params_io.py``). These tests assert:

* every newly-registered Phase-2 key is present in ``DEFAULT_PARAMS`` with its
  expected default value (mode-A round-trip halves),
* a representative subset round-trips GUI-persist -> CSV -> reload -> get_param,
* the M-PRE1 ``denoise_black_offset`` heal (empty -> 100, explicit value kept),
* the M-TRK2 ``track_search_radius`` sentinel normalization (canonical "auto").
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import (
    ensure_default_params,
    get_param,
    load_params_csv,
    migrate_params_csv,
    save_params_csv,
)

_LOOKUP = {p["Parameter"]: p for p in DEFAULT_PARAMS}

# (key, expected_default_value, expected_stage)
_NEWLY_REGISTERED = [
    # M-TRK1
    ("track_save_merged_masks", "False", "track"),
    ("track_save_mitosis_masks", "False", "track"),
    # M-CLS3
    ("classification_model_dir", "models/classification", "classification"),
    # M-PIPE1
    ("csv_filepath", "", "io"),
    # M-VIZ2
    ("viz_data_source", "Local TIFs", "visualization"),
    ("viz_network_zarr_root", "", "visualization"),
    ("viz_network_image_sources", "", "visualization"),
    ("viz_network_mask_sources", "", "visualization"),
    ("viz_enable_annotations", "False", "visualization"),
    ("viz_template_source", "Mitotic Stages (Default)", "visualization"),
    ("viz_template_name", "custom_annotation_template", "visualization"),
    ("viz_template_format", "JSON", "visualization"),
    ("viz_annotation_save_name", "annotations", "visualization"),
    ("viz_ann_add_timestamp", "True", "visualization"),
    ("viz_custom_classes", "", "visualization"),
    ("viz_export_name", "training_annotations", "visualization"),
    ("viz_export_format", "CSV", "visualization"),
    ("viz_export_add_timestamp", "True", "visualization"),
]


@pytest.mark.unit
class TestNewlyRegisteredKeys:
    @pytest.mark.parametrize("key,default,stage", _NEWLY_REGISTERED)
    def test_key_present_with_expected_default(self, key: str, default: str, stage: str) -> None:
        assert key in _LOOKUP, f"{key} missing from DEFAULT_PARAMS"
        assert _LOOKUP[key]["Value"] == default, f"{key} default mismatch"
        assert _LOOKUP[key]["Stage"] == stage, f"{key} stage mismatch"

    def test_no_duplicate_keys_in_registry(self) -> None:
        names = [p["Parameter"] for p in DEFAULT_PARAMS]
        dupes = {n for n in names if names.count(n) > 1}
        assert not dupes, f"duplicate registry keys: {sorted(dupes)}"


@pytest.mark.unit
class TestRoundTripSubset:
    """A representative subset persists GUI-style and survives reload."""

    @pytest.mark.parametrize(
        "key,widget_value,default,expected",
        [
            # bool persisted as 'true'/'false' (collector style)
            ("track_save_merged_masks", "true", False, True),
            ("track_save_mitosis_masks", "false", False, False),
            # str
            ("classification_model_dir", "models/classification", "models/classification", "models/classification"),
            ("viz_template_format", "CSV", "JSON", "CSV"),
        ],
    )
    def test_roundtrip(self, tmp_path: Path, key: str, widget_value: str, default, expected) -> None:
        csv_path = tmp_path / "params.csv"
        save_params_csv(
            csv_path,
            [{"Parameter": key, "Value": widget_value, "Stage": _LOOKUP[key]["Stage"], "Description": ""}],
            backup=False,
        )
        params = load_params_csv(csv_path)
        assert get_param(params, key, default) == expected

    def test_empty_value_falls_back_to_default(self, tmp_path: Path) -> None:
        # csv_filepath persisted empty -> get_param returns the supplied default.
        csv_path = tmp_path / "params.csv"
        save_params_csv(
            csv_path,
            [{"Parameter": "csv_filepath", "Value": "", "Stage": "io", "Description": ""}],
            backup=False,
        )
        params = load_params_csv(csv_path)
        assert get_param(params, "csv_filepath", "fallback") == "fallback"

    def test_fresh_csv_contains_all_new_keys(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "fresh.csv"
        params = ensure_default_params(csv_path)
        for key, _default, _stage in _NEWLY_REGISTERED:
            assert key in params, f"{key} not bootstrapped into a fresh CSV"


@pytest.mark.unit
class TestDenoiseBlackOffsetHeal:
    """M-PRE1: registry default is now 100 (matches runner intent).

    The heal coerces only an empty/blank legacy value to 100; an explicit
    numeric value (especially a deliberate 0) must be preserved.
    """

    def _write(self, csv_path: Path, value: str) -> None:
        save_params_csv(
            csv_path,
            [{"Parameter": "denoise_black_offset", "Value": value, "Stage": "denoise", "Description": ""}],
            backup=False,
        )

    def test_registry_default_is_100(self) -> None:
        assert _LOOKUP["denoise_black_offset"]["Value"] == "100"

    def test_empty_legacy_value_healed_to_100(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "old.csv"
        self._write(csv_path, "")
        migrate_params_csv(csv_path)
        assert load_params_csv(csv_path)["denoise_black_offset"] == "100"

    def test_explicit_zero_preserved(self, tmp_path: Path) -> None:
        # 0 is a deliberate "no offset" choice and must never be rewritten.
        csv_path = tmp_path / "old.csv"
        self._write(csv_path, "0")
        migrate_params_csv(csv_path)
        assert load_params_csv(csv_path)["denoise_black_offset"] == "0"

    def test_explicit_value_preserved(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "old.csv"
        self._write(csv_path, "250")
        migrate_params_csv(csv_path)
        assert load_params_csv(csv_path)["denoise_black_offset"] == "250"


@pytest.mark.unit
class TestTrackSearchRadiusSentinelHeal:
    """M-TRK2: canonical sentinel is the lowercase string "auto".

    Sentinel variants/blank normalize to "auto"; numeric values pass through.
    """

    def _write(self, csv_path: Path, value: str) -> None:
        save_params_csv(
            csv_path,
            [{"Parameter": "track_search_radius", "Value": value, "Stage": "track", "Description": ""}],
            backup=False,
        )

    def test_registry_default_is_auto(self) -> None:
        assert _LOOKUP["track_search_radius"]["Value"] == "auto"

    @pytest.mark.parametrize("legacy", ["auto", "Auto", "AUTO", "  auto  ", ""])
    def test_sentinel_variants_normalized_to_auto(self, tmp_path: Path, legacy: str) -> None:
        csv_path = tmp_path / "old.csv"
        self._write(csv_path, legacy)
        migrate_params_csv(csv_path)
        assert load_params_csv(csv_path)["track_search_radius"] == "auto"

    def test_numeric_value_passes_through(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "old.csv"
        self._write(csv_path, "35")
        migrate_params_csv(csv_path)
        loaded = load_params_csv(csv_path)["track_search_radius"]
        # pandas may serialize the lone numeric row as "35.0"; either is a
        # passthrough (not the sentinel) and parses to the same float.
        assert loaded in ("35", "35.0")
        assert float(loaded) == 35.0
