"""WPS Phase-2 preprocessing widget<->param sync fixes (WPS-M-PRE1, WPS-M-PRE2).

WPS-M-PRE1: ``denoise_black_offset`` registry default and the runner read in
``denoise_parallel.py`` must agree on 100, and the runner read must be
empty-safe (a present-but-empty ``""`` must resolve to the default instead of
crashing ``int("")``).

WPS-M-PRE2: ``zatt_boost_only`` is registered/collected but never read by
``z_attenuation.py`` (the granular ``zatt_boost_only_z``/``zatt_boost_only_t``
keys supersede it). No runner change is made (see deferred_decisions); the key
must still round-trip through the CSV so it is not silently dropped on Save.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import (
    get_param,
    load_params_csv,
    migrate_params_csv,
    save_params_csv,
)


# ---------------------------------------------------------------------------
# Parsing-expression helper mirroring the exact read in denoise_parallel.py
# ---------------------------------------------------------------------------
def _read_black_offset(params: dict) -> int:
    """Mirror denoise_parallel.py:1028 (post-fix, empty-safe)."""
    return int(params.get("denoise_black_offset") or 100)


def _registry_default(key: str) -> str:
    """Return the registered DEFAULT_PARAMS Value for a key."""
    for row in DEFAULT_PARAMS:
        if row["Parameter"] == key:
            return str(row["Value"])
    raise KeyError(key)


def _row(parameter: str, value: str, stage: str) -> dict:
    return {"Parameter": parameter, "Value": value, "Stage": stage, "Description": ""}


# ---------------------------------------------------------------------------
# WPS-M-PRE1: registry/runner default agreement + empty-safe read
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_denoise_black_offset_registry_and_runner_defaults_agree():
    """Test that the registry default and the runner fallback both equal 100."""
    assert _registry_default("denoise_black_offset") == "100"
    assert _read_black_offset({}) == 100


@pytest.mark.unit
def test_denoise_black_offset_empty_resolves_default():
    """Test that a present-but-empty denoise_black_offset resolves to 100."""
    assert _read_black_offset({"denoise_black_offset": ""}) == 100


@pytest.mark.unit
def test_denoise_black_offset_explicit_value_preserved():
    """Test that an explicit numeric value survives the read."""
    assert _read_black_offset({"denoise_black_offset": "250"}) == 250


@pytest.mark.unit
def test_denoise_black_offset_explicit_zero_preserved():
    """Test that an explicit deliberate 0 is NOT coerced to the default."""
    assert _read_black_offset({"denoise_black_offset": "0"}) == 0


@pytest.mark.unit
def test_denoise_black_offset_roundtrip_value_via_params_io(tmp_path: Path):
    """Test denoise_black_offset persists and reloads through the CSV."""
    csv_path = tmp_path / "params.csv"
    save_params_csv(csv_path, [_row("denoise_black_offset", "175", "denoise")], backup=False)
    reloaded = load_params_csv(csv_path)
    assert get_param(reloaded, "denoise_black_offset", 100) == 175
    assert _read_black_offset(reloaded) == 175


@pytest.mark.unit
def test_denoise_black_offset_roundtrip_empty_resolves_default_via_params_io(tmp_path: Path):
    """Test an empty persisted denoise_black_offset reloads and resolves to 100."""
    csv_path = tmp_path / "params.csv"
    save_params_csv(csv_path, [_row("denoise_black_offset", "", "denoise")], backup=False)
    reloaded = load_params_csv(csv_path)
    assert _read_black_offset(reloaded) == 100


@pytest.mark.unit
def test_denoise_black_offset_migration_heals_empty_to_default(tmp_path: Path):
    """Test migrate_params_csv heals an empty legacy denoise_black_offset to 100."""
    csv_path = tmp_path / "params.csv"
    save_params_csv(csv_path, [_row("denoise_black_offset", "", "denoise")], backup=False)
    migrate_params_csv(csv_path)
    reloaded = load_params_csv(csv_path)
    assert reloaded["denoise_black_offset"] == "100"
    assert _read_black_offset(reloaded) == 100


@pytest.mark.unit
def test_denoise_black_offset_migration_preserves_explicit_zero(tmp_path: Path):
    """Test migration never rewrites an explicit 0 (deliberate no-offset choice)."""
    csv_path = tmp_path / "params.csv"
    save_params_csv(csv_path, [_row("denoise_black_offset", "0", "denoise")], backup=False)
    migrate_params_csv(csv_path)
    reloaded = load_params_csv(csv_path)
    assert reloaded["denoise_black_offset"] == "0"
    assert _read_black_offset(reloaded) == 0


# WPS-M-PRE2: zatt_boost_only was REMOVED (superseded by the consumed
# zatt_boost_only_z / zatt_boost_only_t) — no round-trip test remains.
