"""Widget <-> param-sync (WPS) round-trip and migration regression tests.

Covers the Foundation-phase registry + migration changes from
planning/archive/widget-param-sync/WIDGET_PARAM_SYNC_REMEDIATION_PLAN.md:

- Every Phase-1 key is registered in DEFAULT_PARAMS (mode A acceptance).
- denoise_compression / denoise_cudnn_benchmark / denoise_force_device_sharding
  legacy/empty values heal to canonical tokens (zstd fix + H1).
- post_zarr_format / post_compression_backend display labels migrate to
  canonical values (H14).
- crop_threshold_mode legacy capitalized vocabulary migrates to canonical
  lowercase tokens (H20).
- viz_image_sources / viz_mask_sources comma-list round-trip (H16).
- channel_name_map JSON blob round-trip (H21).

Tests persist values the way the collectors would (bool -> 'true'/'false',
list -> comma-join), reload from disk, and read back via get_param, mirroring
the runner contract.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import (
    get_param,
    load_params_csv,
    migrate_params_csv,
    save_params_csv,
)

# Phase-1 keys that the Foundation phase registers in DEFAULT_PARAMS.
PHASE1_REGISTERED_KEYS = [
    # zstd reference fix
    "denoise_compression",
    # H1
    "denoise_cudnn_benchmark",
    "denoise_force_device_sharding",
    # H2
    "denoise_save_queue_depth",
    "denoise_max_inflight",
    "denoise_use_bfloat16",
    "denoise_compile_model",
    "denoise_use_tensorrt",
    "denoise_trt_cache_dir",
    "zatt_input_source",
    # H3
    "seg_fix_fragments_before",
    "seg_fix_fragments_after",
    "seg_fragment_max_pct",
    "seg_load_from_seg_crops",
    # H10 / H11
    "feat_skip_if_exists",
    "feat_csv_compression",
    "feat_masks_count",
    "feat_mask_sets",
    # H12
    "cls_use_balanced_weights",
    "cls_ann_file_mode",
    "cls_ann_existing_file",
    # H15
    "post_manifest_grouping",
    "post_include_performance_report_artifacts",
    "post_include_config_artifacts",
    # H16
    "viz_image_sources",
    "viz_mask_sources",
    # H21
    "channel_name_map",
    # H17 (pipeline_run_visualize / pipeline_scenes were deregistered as dead:
    # no reader anywhere; the canonical persisted key is pipeline_selected_scenes)
    "pipeline_selected_scenes",
]


def _persist(csv_path: Path, rows: list[dict[str, str]]) -> dict[str, str]:
    """Save rows then reload, mirroring the save -> reload runner path."""
    save_params_csv(csv_path, rows, backup=False)
    return load_params_csv(csv_path)


@pytest.mark.unit
class TestPhase1KeysRegistered:
    def test_all_phase1_keys_present_in_defaults(self) -> None:
        registered = {p["Parameter"] for p in DEFAULT_PARAMS}
        missing = [k for k in PHASE1_REGISTERED_KEYS if k not in registered]
        assert missing == [], f"Phase-1 keys missing from DEFAULT_PARAMS: {missing}"

    def test_h1_bool_defaults_are_empty_safe_canonical(self) -> None:
        """H1 default-on flags resolve True when value is empty or missing."""
        lookup = {p["Parameter"]: p for p in DEFAULT_PARAMS}
        for key in ("denoise_cudnn_benchmark", "denoise_force_device_sharding"):
            # Registry default token is canonical "true".
            assert lookup[key]["Value"] == "true"
            # Missing key -> default True.
            assert get_param({}, key, True) is True
            # Present-but-empty "" -> default True (empty-safe read).
            assert get_param({key: ""}, key, True) is True
            # Explicit "false" -> False.
            assert get_param({key: "false"}, key, True) is False

    def test_denoise_compression_registry_default_is_zstd(self) -> None:
        lookup = {p["Parameter"]: p for p in DEFAULT_PARAMS}
        assert lookup["denoise_compression"]["Value"] == "zstd"
        assert lookup["denoise_compression"]["Stage"] == "denoise"


@pytest.mark.unit
class TestDenoiseCompressionHeal:
    def _migrate_value(self, tmp_path: Path, value: str) -> str:
        csv_path = tmp_path / "params.csv"
        save_params_csv(
            csv_path,
            [
                {
                    "Parameter": "denoise_compression",
                    "Value": value,
                    "Stage": "denoise",
                    "Description": "",
                }
            ],
            backup=False,
        )
        migrate_params_csv(csv_path)
        return load_params_csv(csv_path)["denoise_compression"]

    def test_empty_heals_to_zstd(self, tmp_path: Path) -> None:
        assert self._migrate_value(tmp_path, "") == "zstd"

    def test_invalid_heals_to_zstd(self, tmp_path: Path) -> None:
        assert self._migrate_value(tmp_path, "lzma") == "zstd"

    def test_valid_value_preserved(self, tmp_path: Path) -> None:
        assert self._migrate_value(tmp_path, "zlib") == "zlib"
        assert self._migrate_value(tmp_path, "none") == "none"

    def test_uppercase_valid_value_normalized(self, tmp_path: Path) -> None:
        assert self._migrate_value(tmp_path, "ZSTD") == "zstd"


@pytest.mark.unit
class TestH1BoolHeal:
    @pytest.mark.parametrize("key", ["denoise_cudnn_benchmark", "denoise_force_device_sharding"])
    def test_empty_heals_to_true(self, tmp_path: Path, key: str) -> None:
        csv_path = tmp_path / "params.csv"
        save_params_csv(
            csv_path,
            [{"Parameter": key, "Value": "", "Stage": "denoise", "Description": ""}],
            backup=False,
        )
        migrate_params_csv(csv_path)
        params = load_params_csv(csv_path)
        assert params[key] == "true"
        assert get_param(params, key, True) is True

    @pytest.mark.parametrize("key", ["denoise_cudnn_benchmark", "denoise_force_device_sharding"])
    def test_false_preserved(self, tmp_path: Path, key: str) -> None:
        csv_path = tmp_path / "params.csv"
        save_params_csv(
            csv_path,
            [{"Parameter": key, "Value": "False", "Stage": "denoise", "Description": ""}],
            backup=False,
        )
        migrate_params_csv(csv_path)
        params = load_params_csv(csv_path)
        assert params[key] == "false"
        assert get_param(params, key, True) is False


@pytest.mark.unit
class TestH14LabelMigration:
    def _migrate(self, tmp_path: Path, key: str, value: str) -> str:
        csv_path = tmp_path / "params.csv"
        save_params_csv(
            csv_path,
            [{"Parameter": key, "Value": value, "Stage": "postprocess", "Description": ""}],
            backup=False,
        )
        migrate_params_csv(csv_path)
        return load_params_csv(csv_path)[key]

    def test_zarr_format_label_v2_to_canonical(self, tmp_path: Path) -> None:
        assert self._migrate(tmp_path, "post_zarr_format", "v2 (napari compatible)") == "2"

    def test_zarr_format_label_v3_to_canonical(self, tmp_path: Path) -> None:
        assert self._migrate(tmp_path, "post_zarr_format", "v3") == "3"

    def test_zarr_format_canonical_preserved(self, tmp_path: Path) -> None:
        assert self._migrate(tmp_path, "post_zarr_format", "3") == "3"

    def test_compression_backend_blosc_label_to_canonical(self, tmp_path: Path) -> None:
        assert self._migrate(tmp_path, "post_compression_backend", "Blosc Zstd (default)") == "blosc"

    def test_compression_backend_nvcomp_label_to_canonical(self, tmp_path: Path) -> None:
        assert self._migrate(tmp_path, "post_compression_backend", "nvCOMP Zstd (experimental)") == "nvcomp"


@pytest.mark.unit
class TestCropThresholdModeMigration:
    @pytest.mark.parametrize(
        ("legacy", "canonical"),
        [
            ("Auto (robust)", "auto"),
            ("Otsu", "otsu"),
            ("Percentile", "percentile"),
            ("Manual Intensity", "manual"),
            ("Manual", "manual"),
            ("percentile", "percentile"),
            ("", "percentile"),
        ],
    )
    def test_legacy_vocabulary_maps_to_canonical(self, tmp_path: Path, legacy: str, canonical: str) -> None:
        csv_path = tmp_path / "params.csv"
        save_params_csv(
            csv_path,
            [
                {
                    "Parameter": "crop_threshold_mode",
                    "Value": legacy,
                    "Stage": "load_data",
                    "Description": "",
                }
            ],
            backup=False,
        )
        migrate_params_csv(csv_path)
        assert load_params_csv(csv_path)["crop_threshold_mode"] == canonical


@pytest.mark.unit
class TestCommaListRoundTrip:
    @pytest.mark.parametrize("key", ["viz_image_sources", "viz_mask_sources"])
    def test_comma_list_round_trips(self, tmp_path: Path, key: str) -> None:
        csv_path = tmp_path / "params.csv"
        widget_value = ["Raw_Denoised", "FixedOffsetCorrected", "ZattCorrected"]
        # Collectors persist a multiselect as a comma-joined string.
        persisted = ",".join(widget_value)
        params = _persist(
            csv_path,
            [{"Parameter": key, "Value": persisted, "Stage": "visualization", "Description": ""}],
        )
        assert params[key] == persisted
        # Runner-side split reconstructs the list.
        assert [s for s in get_param(params, key, "").split(",") if s] == widget_value

    @pytest.mark.parametrize("key", ["viz_image_sources", "viz_mask_sources"])
    def test_empty_comma_list_round_trips(self, tmp_path: Path, key: str) -> None:
        csv_path = tmp_path / "params.csv"
        params = _persist(
            csv_path,
            [{"Parameter": key, "Value": "", "Stage": "visualization", "Description": ""}],
        )
        assert get_param(params, key, "") == ""


@pytest.mark.unit
class TestChannelNameMapJsonRoundTrip:
    def test_json_blob_round_trips(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "params.csv"
        mapping = {"0": "EGFP", "1": "mCherry", "2": "BF"}
        blob = json.dumps(mapping)
        params = _persist(
            csv_path,
            [{"Parameter": "channel_name_map", "Value": blob, "Stage": "io", "Description": ""}],
        )
        assert params["channel_name_map"] == blob
        # Runner-side read parses the JSON blob back to the original mapping.
        assert json.loads(get_param(params, "channel_name_map", "{}")) == mapping

    def test_empty_blob_reads_default(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "params.csv"
        params = _persist(
            csv_path,
            [{"Parameter": "channel_name_map", "Value": "", "Stage": "io", "Description": ""}],
        )
        # Empty -> empty-safe read returns the default sentinel.
        assert get_param(params, "channel_name_map", "{}") == "{}"
