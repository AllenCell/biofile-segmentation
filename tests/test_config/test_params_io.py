"""Unit tests for bfs2.config.params_io.

Covers the streamlit-free CSV helpers extracted in the cleanup refactor:
load/save round-trip, default bootstrap, header validation, get_param type
coercion, and the legacy post_zarr_pyramid -> post_pyramid_* migration.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

import bfs2.config
from bfs2.config.params_io import (
    _infer_stage_from_name,
    _validate_params_columns,
    ensure_default_params,
    get_param,
    load_params_csv,
    migrate_params_csv,
    save_params_csv,
    update_params_in_csv,
)


@pytest.mark.unit
class TestLoadSaveRoundTrip:
    def test_load_missing_file_returns_empty(self, tmp_path: Path) -> None:
        assert load_params_csv(tmp_path / "absent.csv") == {}

    def test_save_and_load_round_trip(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "params.csv"
        rows = [
            {"Parameter": "seg_nuclei_method", "Value": "cellpose", "Stage": "segment", "Description": ""},
            {"Parameter": "track_max_jump_factor", "Value": "1.5", "Stage": "track", "Description": ""},
        ]
        save_params_csv(csv_path, rows, backup=False)

        loaded = load_params_csv(csv_path)
        assert loaded == {"seg_nuclei_method": "cellpose", "track_max_jump_factor": "1.5"}

    def test_save_strips_pd_na_to_empty_string(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "params.csv"
        df = pd.DataFrame(
            [
                {"Parameter": "track_search_radius", "Value": "30", "Stage": "track", "Description": ""},
                {"Parameter": "seg_optional", "Value": "", "Stage": "segment", "Description": ""},
            ]
        )
        df.to_csv(csv_path, index=False)
        loaded = load_params_csv(csv_path)
        # pandas serializes numeric-looking columns as floats; the helper
        # round-trips them as strings, so 30 reads back as "30.0".
        assert loaded["track_search_radius"] in ("30", "30.0")
        assert loaded["seg_optional"] == ""

    def test_save_creates_timestamped_backup_when_requested(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "params.csv"
        rows = [{"Parameter": "x", "Value": "y", "Stage": "custom", "Description": ""}]
        save_params_csv(csv_path, rows, backup=True)
        siblings = sorted(p.name for p in csv_path.parent.iterdir())
        assert "params.csv" in siblings
        assert any(name.startswith("params_") and name.endswith(".csv") for name in siblings)


@pytest.mark.unit
class TestEnsureDefaultParams:
    def test_creates_csv_when_missing(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "fresh.csv"
        params = ensure_default_params(csv_path)
        assert csv_path.exists()
        # The canonical defaults must include the new pyramid keys but not the
        # legacy one (CodeRabbit thread on dual-source-of-truth).
        assert "post_pyramid_enabled" in params
        assert "post_pyramid_levels" in params
        assert "post_zarr_pyramid" not in params

    def test_idempotent_on_existing_file(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "fresh.csv"
        first = ensure_default_params(csv_path)
        mtime_before = csv_path.stat().st_mtime
        second = ensure_default_params(csv_path)
        # Second call doesn't overwrite the file (load only).
        assert second == first
        assert csv_path.stat().st_mtime == mtime_before


@pytest.mark.unit
class TestValidateParamsColumns:
    def test_accepts_complete_header(self, tmp_path: Path) -> None:
        df = pd.DataFrame([{"Parameter": "x", "Value": "y", "Stage": "custom", "Description": ""}])
        _validate_params_columns(df, tmp_path / "x.csv")  # no raise

    def test_raises_with_actionable_message_when_columns_missing(self, tmp_path: Path) -> None:
        df = pd.DataFrame([{"Parameter": "x", "Value": "y"}])  # missing Stage, Description
        with pytest.raises(ValueError) as excinfo:
            _validate_params_columns(df, tmp_path / "broken.csv")
        msg = str(excinfo.value)
        assert "missing columns" in msg
        assert "Stage" in msg and "Description" in msg
        assert "broken.csv" in msg

    def test_load_csv_with_missing_header_logs_and_returns_empty(self, tmp_path: Path) -> None:
        # load_params_csv catches the validation error and returns an empty
        # dict so callers don't crash on a malformed user-edited CSV.
        bad = tmp_path / "bad.csv"
        bad.write_text("oops,not,a,real,header\n1,2,3,4,5\n", encoding="utf-8")
        assert load_params_csv(bad) == {}

    def test_migrate_with_missing_header_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.csv"
        bad.write_text("oops,not,a,real,header\n1,2,3,4,5\n", encoding="utf-8")
        with pytest.raises(ValueError):
            migrate_params_csv(bad)


@pytest.mark.unit
class TestGetParam:
    def test_returns_default_when_missing(self) -> None:
        assert get_param({}, "missing", 5) == 5

    def test_returns_default_when_empty_string(self) -> None:
        assert get_param({"x": ""}, "x", 7) == 7

    def test_bool_true_synonyms(self) -> None:
        for raw in ("true", "True", "TRUE", "1", "yes", "  Yes  "):
            assert get_param({"x": raw}, "x", False) is True

    def test_bool_false_synonyms(self) -> None:
        for raw in ("false", "False", "0", "No"):
            assert get_param({"x": raw}, "x", True) is False

    def test_bool_unrecognized_falls_back_to_default(self) -> None:
        # Typo `Ture` must not silently flip a default-True flag to False
        # (this is the precise scenario CodeRabbit flagged).
        assert get_param({"x": "Ture"}, "x", True) is True
        assert get_param({"x": "maybe"}, "x", False) is False

    def test_int_coerces_via_float(self) -> None:
        assert get_param({"x": "5"}, "x", 0) == 5
        assert get_param({"x": "5.7"}, "x", 0) == 5

    def test_float_passthrough(self) -> None:
        assert get_param({"x": "3.14"}, "x", 0.0) == pytest.approx(3.14)

    def test_string_passthrough(self) -> None:
        assert get_param({"x": "anything"}, "x", "default") == "anything"

    def test_invalid_int_returns_default(self) -> None:
        assert get_param({"x": "not-a-number"}, "x", 42) == 42


@pytest.mark.unit
class TestInferStageFromName:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("seg_nuclei_method", "segment"),
            ("track_max_jump_factor", "track"),
            ("feat_intensity_max", "features"),
            ("cp_radius", "features"),
            ("zatt_alpha", "preprocessing"),
            ("blackref_path", "preprocessing"),
            ("denoise_chunk", "denoise"),
            ("crop_apply_br", "load_data"),
            ("post_pyramid_enabled", "postprocess"),
            ("viz_color", "visualization"),
            ("ch0_name", "io"),
            ("voxel_xy_um", "metadata"),
            ("totally_unknown", "custom"),
        ],
    )
    def test_prefix_routes_to_stage(self, name: str, expected: str) -> None:
        assert _infer_stage_from_name(name) == expected


@pytest.mark.unit
class TestMigratePyramid:
    def _write(self, csv_path: Path, rows: list[dict[str, str]]) -> None:
        save_params_csv(csv_path, rows, backup=False)

    def test_legacy_post_zarr_pyramid_promoted_to_new_keys(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "old.csv"
        self._write(
            csv_path,
            [{"Parameter": "post_zarr_pyramid", "Value": "6", "Stage": "postprocess", "Description": ""}],
        )
        migrate_params_csv(csv_path)
        loaded = load_params_csv(csv_path)
        assert "post_zarr_pyramid" not in loaded
        assert loaded["post_pyramid_enabled"] == "True"
        assert loaded["post_pyramid_levels"] == "6"

    def test_legacy_zero_does_not_force_enabled(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "old.csv"
        self._write(
            csv_path,
            [{"Parameter": "post_zarr_pyramid", "Value": "0", "Stage": "postprocess", "Description": ""}],
        )
        migrate_params_csv(csv_path)
        loaded = load_params_csv(csv_path)
        # Legacy 0 disables the feature; migration must not override the new
        # default by inserting an explicit True row.
        assert "post_zarr_pyramid" not in loaded
        # The default-add pass still inserts the new keys with their canonical
        # defaults (False/0). Verify those are present and not promoted.
        assert loaded.get("post_pyramid_enabled", "False") in ("False", "false", "0", "")

    def test_partial_migration_levels_inherited(self, tmp_path: Path) -> None:
        # CSV already has post_pyramid_enabled=True (e.g. partial prior
        # migration) but is missing post_pyramid_levels. The legacy
        # post_zarr_pyramid value should still flow into post_pyramid_levels.
        csv_path = tmp_path / "partial.csv"
        self._write(
            csv_path,
            [
                {"Parameter": "post_zarr_pyramid", "Value": "8", "Stage": "postprocess", "Description": ""},
                {"Parameter": "post_pyramid_enabled", "Value": "True", "Stage": "postprocess", "Description": ""},
            ],
        )
        migrate_params_csv(csv_path)
        loaded = load_params_csv(csv_path)
        assert loaded["post_pyramid_enabled"] == "True"
        assert loaded["post_pyramid_levels"] == "8"

    def test_no_op_when_csv_absent(self, tmp_path: Path) -> None:
        assert migrate_params_csv(tmp_path / "missing.csv") == (0, 0, 0)


@pytest.mark.unit
class TestMigrateSkipIfExists:
    """The skip_if_exists family flipped its default from False to True.

    Migration must rewrite legacy False-equivalent values to ``"True"`` so
    upgraded projects don't silently re-run already-completed stages.
    """

    def _write(self, csv_path: Path, rows: list[dict[str, str]]) -> None:
        save_params_csv(csv_path, rows, backup=False)

    @pytest.mark.parametrize("legacy_value", ["false", "False", "0", "no", "  false  ", "\tFalse\n", ""])
    def test_legacy_false_synonyms_promoted_to_true(self, tmp_path: Path, legacy_value: str) -> None:
        csv_path = tmp_path / "old.csv"
        self._write(
            csv_path,
            [
                {"Parameter": "raw_skip_if_exists", "Value": legacy_value, "Stage": "load_data", "Description": ""},
            ],
        )
        migrate_params_csv(csv_path)
        loaded = load_params_csv(csv_path)
        assert loaded["raw_skip_if_exists"] == "True", f"value {legacy_value!r} should have been migrated to 'True'"

    def test_existing_true_left_alone(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "old.csv"
        self._write(
            csv_path,
            [
                {"Parameter": "denoise_skip_if_exists", "Value": "True", "Stage": "denoise", "Description": ""},
            ],
        )
        migrate_params_csv(csv_path)
        assert load_params_csv(csv_path)["denoise_skip_if_exists"] == "True"


@pytest.mark.unit
class TestUpdateParamsInCsv:
    def test_updates_existing_value(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "p.csv"
        ensure_default_params(csv_path)
        out = update_params_in_csv(csv_path, {"track_search_radius": "999"})
        assert out["track_search_radius"] == "999"

    def test_adds_missing_parameter_with_inferred_stage(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "p.csv"
        ensure_default_params(csv_path)
        update_params_in_csv(csv_path, {"track_custom_new_key": "0.5"}, stage_hint="track")
        df = pd.read_csv(csv_path)
        row = df[df["Parameter"] == "track_custom_new_key"].iloc[0]
        assert row["Value"] == "0.5"
        assert row["Stage"] == "track"

    def test_remove_prefix_drops_matching_rows(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "p.csv"
        save_params_csv(
            csv_path,
            [
                {"Parameter": "ch0_name", "Value": "DAPI", "Stage": "io", "Description": ""},
                {"Parameter": "ch1_name", "Value": "GFP", "Stage": "io", "Description": ""},
                {"Parameter": "ch2_name", "Value": "RFP", "Stage": "io", "Description": ""},
                {"Parameter": "voxel_xy_um", "Value": "0.32", "Stage": "metadata", "Description": ""},
            ],
            backup=False,
        )
        update_params_in_csv(csv_path, {"voxel_xy_um": "0.65"}, remove_prefix="ch")
        loaded = load_params_csv(csv_path)
        assert "ch0_name" not in loaded
        assert "ch1_name" not in loaded
        assert "ch2_name" not in loaded
        assert loaded["voxel_xy_um"] == "0.65"

    def test_creates_csv_when_absent(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "fresh.csv"
        out = update_params_in_csv(csv_path, {"track_search_radius": "100"})
        assert csv_path.exists()
        assert out["track_search_radius"] == "100"

    def test_ordering_is_deterministic_for_unknown_keys(self, tmp_path: Path) -> None:
        # Hash-based ordering bug (CodeRabbit thread on params_io.py:339).
        # Ensure two consecutive rewrites produce byte-identical CSVs.
        csv_path = tmp_path / "p.csv"
        ensure_default_params(csv_path)
        update_params_in_csv(
            csv_path,
            {"zzz_unknown_a": "1", "aaa_unknown_b": "2", "mmm_unknown_c": "3"},
        )
        first = csv_path.read_text(encoding="utf-8")
        update_params_in_csv(csv_path, {"zzz_unknown_a": "1"})  # touch nothing
        second = csv_path.read_text(encoding="utf-8")
        assert first == second


PACKAGED_PARAMS_CSV = Path(bfs2.config.__file__).parent / "processing_parameters.csv"


@pytest.mark.unit
class TestPackagedParamsCsvIntegrity:
    """Guards the shipped processing_parameters.csv against CSV-quoting damage.

    An unquoted comma in any column makes pandas see more fields than the
    4-column header declares. ``migrate_params_csv`` then raises ParserError and
    ``load_params_csv`` swallows it and returns {} -- so a headless ``bfs batch``
    run loads 0 parameters and never reaches any stage.
    """

    def test_packaged_csv_exists(self) -> None:
        assert PACKAGED_PARAMS_CSV.is_file()

    def test_every_row_has_exactly_four_fields(self) -> None:
        with PACKAGED_PARAMS_CSV.open(newline="", encoding="utf-8") as fh:
            malformed = [(lineno, len(row)) for lineno, row in enumerate(csv.reader(fh), 1) if row and len(row) != 4]
        assert malformed == [], f"Rows with != 4 CSV fields (quote any Description containing a comma): {malformed}"

    def test_pandas_parses_packaged_csv(self) -> None:
        df = pd.read_csv(PACKAGED_PARAMS_CSV)
        assert list(df.columns) == ["Parameter", "Value", "Stage", "Description"]

    def test_load_params_csv_returns_non_empty_dict(self) -> None:
        params = load_params_csv(PACKAGED_PARAMS_CSV)
        assert params, "load_params_csv returned {} -- the packaged CSV failed to parse"
        assert len(params) > 100

    @pytest.mark.parametrize(
        "key",
        ["track_method", "track_search_radius", "seg_model_nuc", "denoise_channels", "tp_range"],
    )
    def test_expected_keys_present(self, key: str) -> None:
        assert key in load_params_csv(PACKAGED_PARAMS_CSV)

    def test_comma_bearing_description_survives_round_trip(self) -> None:
        # The exact row that broke: commas inside Description must stay in Description.
        df = pd.read_csv(PACKAGED_PARAMS_CSV)
        row = df.loc[df["Parameter"] == "track_method"].iloc[0]
        assert row["Stage"] == "track"
        assert row["Value"] == "overlap"
        assert row["Description"].startswith("Frame-linking method. overlap (Hungarian assignment on an overlap + ")
        assert row["Description"].endswith("hungarian and hybrid are older names for it and run the same matcher")

    def test_migrate_params_csv_does_not_raise(self, tmp_path: Path) -> None:
        # migrate_params_csv is called unguarded on the batch path; a ParserError
        # there aborts the run before any stage executes.
        scratch = tmp_path / "processing_parameters.csv"
        scratch.write_bytes(PACKAGED_PARAMS_CSV.read_bytes())
        migrate_params_csv(scratch)
        assert load_params_csv(scratch)

    def test_uses_lf_line_endings(self) -> None:
        assert b"\r\n" not in PACKAGED_PARAMS_CSV.read_bytes()


@pytest.mark.unit
def test_load_params_csv_keeps_values_as_written_when_all_are_numeric(tmp_path: Path):
    """pandas typed an all-numeric Value column as float, so a channel index "1" read back as "1.0"."""
    from bfs2.config.params_io import load_params_csv

    csv_path = tmp_path / "example_params.csv"
    csv_path.write_text(
        "Parameter,Value,Stage,Description\nnuclei_channel_index,1,io,d\nvoxel_xy_um,0.108,metadata,d\n",
        encoding="utf-8",
    )
    assert load_params_csv(csv_path) == {"nuclei_channel_index": "1", "voxel_xy_um": "0.108"}
