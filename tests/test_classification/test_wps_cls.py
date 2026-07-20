"""WPS-H12 round-trip tests for classification annotation/training widget keys.

The classification page binds these three widgets to registered CSV keys (no
``param_name`` override, so the widget key *is* the CSV key):

- ``cls_use_balanced_weights`` (``sm.checkbox`` at classification.py:1188)
- ``cls_ann_file_mode`` (``sm.radio`` at classification.py:803)
- ``cls_ann_existing_file`` (``sm.selectbox`` at classification.py:822)

All three use the ``StateManager`` wrappers, which auto-hydrate from CSV via
``initialize_key`` (``get_param``) and auto-persist via the ``_make_on_change``
callback (``set_param(..., save=True)``: bool -> ``"true"``/``"false"``, str
as-is). They are also collected by ``collect_classification_widgets``. The only
defect on ``main`` was that the keys were absent from ``DEFAULT_PARAMS``; the
Foundation phase registered them.

These tests exercise the pure GUI->CSV->reload round-trip via
``bfs2.config.params_io``, mirroring how the on_change collector persists and how
``initialize_key`` rehydrates, rather than the Streamlit widget itself.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import get_param, load_params_csv, save_params_csv

CLS_KEYS = ("cls_use_balanced_weights", "cls_ann_file_mode", "cls_ann_existing_file")


def _registry_row(name: str) -> dict[str, str]:
    for row in DEFAULT_PARAMS:
        if row.get("Parameter") == name:
            return row
    raise AssertionError(f"{name} not registered in DEFAULT_PARAMS")


def _persist(value: object) -> str:
    """Serialize a session value the way ``_make_on_change`` does."""
    if isinstance(value, bool):
        return str(value).lower()
    if value is None:
        return ""
    return str(value)


def _roundtrip(csv_path: Path, key: str, value: object, default: object) -> object:
    """Persist as the on_change collector does, reload, and read back."""
    rows = [{"Parameter": key, "Value": _persist(value), "Stage": "classification", "Description": ""}]
    save_params_csv(csv_path, rows, backup=False)
    reloaded = load_params_csv(csv_path)
    return get_param(reloaded, key, default)


@pytest.mark.unit
@pytest.mark.parametrize("key", CLS_KEYS)
def test_cls_key_registered_in_classification_stage(key: str) -> None:
    """Test that all three WPS-H12 keys are registered under the classification stage."""
    row = _registry_row(key)
    assert row["Stage"] == "classification"


@pytest.mark.unit
def test_cls_use_balanced_weights_roundtrips_true(tmp_path: Path) -> None:
    """Test that a checked balanced-weights box survives GUI->CSV->reload as True."""
    result = _roundtrip(tmp_path / "processing_parameters.csv", "cls_use_balanced_weights", True, False)
    assert result is True


@pytest.mark.unit
def test_cls_use_balanced_weights_roundtrips_false(tmp_path: Path) -> None:
    """Test that an unchecked balanced-weights box survives GUI->CSV->reload as False."""
    result = _roundtrip(tmp_path / "processing_parameters.csv", "cls_use_balanced_weights", False, False)
    assert result is False


@pytest.mark.unit
def test_cls_ann_file_mode_roundtrips_existing_choice(tmp_path: Path) -> None:
    """Test that the 'continue existing' annotation mode survives the round-trip verbatim."""
    choice = "Continue existing annotation file"
    result = _roundtrip(tmp_path / "processing_parameters.csv", "cls_ann_file_mode", choice, "New annotation file")
    assert result == choice


@pytest.mark.unit
def test_cls_ann_file_mode_default_when_unset(tmp_path: Path) -> None:
    """Test that an absent file-mode key falls back to the New-annotation default."""
    save_params_csv(tmp_path / "processing_parameters.csv", [], backup=False)
    reloaded = load_params_csv(tmp_path / "processing_parameters.csv")
    assert get_param(reloaded, "cls_ann_file_mode", "New annotation file") == "New annotation file"


@pytest.mark.unit
def test_cls_ann_existing_file_roundtrips_filename(tmp_path: Path) -> None:
    """Test that a selected existing annotation filename survives GUI->CSV->reload."""
    fname = "run42_annotations.json"
    result = _roundtrip(tmp_path / "processing_parameters.csv", "cls_ann_existing_file", fname, "")
    assert result == fname


@pytest.mark.unit
def test_cls_ann_existing_file_empty_roundtrips_to_default(tmp_path: Path) -> None:
    """Test that a blank existing-file value reloads as the empty default (empty-safe read)."""
    result = _roundtrip(tmp_path / "processing_parameters.csv", "cls_ann_existing_file", "", "")
    assert result == ""
