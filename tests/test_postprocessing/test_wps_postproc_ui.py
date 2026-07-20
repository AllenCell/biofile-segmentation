"""WPS-H14 / WPS-H15: postprocess widget <-> param-CSV round-trips.

H14 (mode D): the Zarr Format / Compression Backend selectboxes now persist the
CANONICAL value ("2"/"3", "blosc"/"nvcomp") while displaying friendly labels via
``format_func``. Because ``sm.selectbox`` binds the option value directly to the
widget key and ``_make_on_change`` writes ``str(value)`` to the CSV, the canonical
option string is what lands in the CSV.

H15 (UI half): ``post_manifest_grouping``, ``post_include_performance_report_artifacts``
and ``post_include_config_artifacts`` are now registered, so the normal ``sm.*``
param path round-trips them.

These tests exercise the pure data-layer round-trip via ``bfs2.config.params_io``
(persist as the collectors would -> reload -> ``get_param``) plus the migration heal
that converts legacy display-label CSVs to canonical values.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.config.params_io import (
    DEFAULT_PARAMS,
    get_param,
    load_params_csv,
    migrate_params_csv,
    save_params_csv,
)


def _default_rows() -> list[dict[str, str]]:
    """Fresh copy of DEFAULT_PARAMS rows."""
    return [dict(row) for row in DEFAULT_PARAMS]


def _set_value(rows: list[dict[str, str]], name: str, value: str) -> None:
    """Persist a value into the rows list the way a collector save would."""
    for row in rows:
        if row["Parameter"] == name:
            row["Value"] = value
            return
    rows.append({"Parameter": name, "Value": value, "Stage": "postprocess", "Description": ""})


def _roundtrip(tmp_path: Path, name: str, value: str, default):
    """Persist -> reload -> get_param, returning the reloaded value."""
    rows = _default_rows()
    _set_value(rows, name, value)
    csv_path = tmp_path / "params.csv"
    save_params_csv(csv_path, rows, backup=False)
    reloaded = load_params_csv(csv_path)
    return get_param(reloaded, name, default)


# --------------------------------------------------------------------------- #
# WPS-H14 — canonical persistence (not labels)
# --------------------------------------------------------------------------- #


@pytest.mark.unit
@pytest.mark.parametrize("canonical", ["2", "3"])
def test_post_zarr_format_persists_canonical_roundtrip(tmp_path, canonical):
    """post_zarr_format stores "2"/"3" (not the friendly label) and round-trips."""
    result = _roundtrip(tmp_path, "post_zarr_format", canonical, default="2")
    assert result == canonical


@pytest.mark.unit
@pytest.mark.parametrize("canonical", ["blosc", "nvcomp"])
def test_post_compression_backend_persists_canonical_roundtrip(tmp_path, canonical):
    """post_compression_backend stores "blosc"/"nvcomp" and round-trips."""
    result = _roundtrip(tmp_path, "post_compression_backend", canonical, default="blosc")
    assert result == canonical


@pytest.mark.unit
def test_post_zarr_format_csv_holds_canonical_not_label(tmp_path):
    """After save the raw CSV cell is the canonical "2", never the display label."""
    rows = _default_rows()
    _set_value(rows, "post_zarr_format", "2")
    csv_path = tmp_path / "params.csv"
    save_params_csv(csv_path, rows, backup=False)
    raw = load_params_csv(csv_path)["post_zarr_format"]
    assert raw == "2"
    assert "napari" not in raw.lower()


@pytest.mark.unit
def test_post_compression_backend_csv_holds_canonical_not_label(tmp_path):
    """After save the raw CSV cell is the canonical "blosc", never the display label."""
    rows = _default_rows()
    _set_value(rows, "post_compression_backend", "blosc")
    csv_path = tmp_path / "params.csv"
    save_params_csv(csv_path, rows, backup=False)
    raw = load_params_csv(csv_path)["post_compression_backend"]
    assert raw == "blosc"
    assert "blosc zstd" not in raw.lower()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("legacy_label", "expected"),
    [
        ("v2 (napari compatible)", "2"),
        ("v3", "3"),
    ],
)
def test_post_zarr_format_migration_heals_legacy_label(tmp_path, legacy_label, expected):
    """A legacy CSV holding the display label migrates to the canonical int string."""
    rows = _default_rows()
    _set_value(rows, "post_zarr_format", legacy_label)
    csv_path = tmp_path / "params.csv"
    save_params_csv(csv_path, rows, backup=False)
    migrate_params_csv(csv_path)
    assert load_params_csv(csv_path)["post_zarr_format"] == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("legacy_label", "expected"),
    [
        ("Blosc Zstd (default)", "blosc"),
        ("nvCOMP Zstd (experimental)", "nvcomp"),
    ],
)
def test_post_compression_backend_migration_heals_legacy_label(tmp_path, legacy_label, expected):
    """A legacy CSV holding the display label migrates to the canonical backend token."""
    rows = _default_rows()
    _set_value(rows, "post_compression_backend", legacy_label)
    csv_path = tmp_path / "params.csv"
    save_params_csv(csv_path, rows, backup=False)
    migrate_params_csv(csv_path)
    assert load_params_csv(csv_path)["post_compression_backend"] == expected


# --------------------------------------------------------------------------- #
# WPS-H15 — three keys now registered and round-trip
# --------------------------------------------------------------------------- #


@pytest.mark.unit
@pytest.mark.parametrize("value", ["per_scene", "per_type"])
def test_post_manifest_grouping_roundtrip(tmp_path, value):
    """post_manifest_grouping survives Save/reload."""
    assert _roundtrip(tmp_path, "post_manifest_grouping", value, default="per_scene") == value


@pytest.mark.unit
@pytest.mark.parametrize("value", [True, False])
def test_post_include_performance_report_artifacts_roundtrip(tmp_path, value):
    """post_include_performance_report_artifacts survives Save/reload as a bool."""
    persisted = str(value).lower()  # collector serializes bool -> 'true'/'false'
    assert _roundtrip(tmp_path, "post_include_performance_report_artifacts", persisted, default=False) is value


@pytest.mark.unit
@pytest.mark.parametrize("value", [True, False])
def test_post_include_config_artifacts_roundtrip(tmp_path, value):
    """post_include_config_artifacts survives Save/reload as a bool."""
    persisted = str(value).lower()
    assert _roundtrip(tmp_path, "post_include_config_artifacts", persisted, default=True) is value


@pytest.mark.unit
def test_h15_keys_registered_in_defaults():
    """All three H15 keys are present in DEFAULT_PARAMS (Foundation requirement)."""
    names = {row["Parameter"] for row in DEFAULT_PARAMS}
    assert {
        "post_manifest_grouping",
        "post_include_performance_report_artifacts",
        "post_include_config_artifacts",
    } <= names
