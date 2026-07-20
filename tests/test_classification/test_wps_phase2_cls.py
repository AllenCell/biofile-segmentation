"""WPS Phase-2 (MEDIUM) round-trip tests for classification key alignment.

Covers the three CLASSIFY2 tasks (all key-alignment / round-trip, no new behavior):

- **WPS-M-CLS1 (mode B):** the classification page reads/writes the *plural*
  ``cls_annotation_image_sources`` / ``cls_annotation_mask_sources`` keys
  (``sm.multiselect`` at classification.py:759/781). The *singular*
  ``cls_annotation_image_source`` / ``cls_annotation_mask_source`` keys are never
  used by the page. Tests assert the plural keys round-trip via
  ``bfs2.config.params_io`` and that the page source contains no singular orphan.
- **WPS-M-CLS2 (mode B):** the page uses a single model-type key
  ``cls_model_type`` (``sm.selectbox`` at classification.py:1127). The legacy
  duplicate ``classify_type`` is never read/written by the page. Tests assert the
  single key round-trips and that the page source contains no ``classify_type``.
- **WPS-M-CLS3 (mode A):** ``classification_model_dir`` is registered by the
  Foundation phase and read by the page via ``get_param`` (classification.py:1449).
  Tests assert it is registered and round-trips.

These exercise the pure GUI->CSV->reload round-trip via ``bfs2.config.params_io``
(mirroring how the on_change collector persists and how ``initialize_key``
rehydrates), plus a source-level guard on the page itself.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import get_param, load_params_csv, save_params_csv

_PAGE = Path(__file__).resolve().parents[2] / "bfs2" / "ui" / "streamlit_app" / "pages" / "classification.py"

PLURAL_KEYS = ("cls_annotation_image_sources", "cls_annotation_mask_sources")
SINGULAR_ORPHANS = ("cls_annotation_image_source", "cls_annotation_mask_source")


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
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    return str(value)


def _roundtrip(csv_path: Path, key: str, value: object, default: object) -> object:
    """Persist as the on_change collector does, reload, and read back."""
    rows = [{"Parameter": key, "Value": _persist(value), "Stage": "classification", "Description": ""}]
    save_params_csv(csv_path, rows, backup=False)
    reloaded = load_params_csv(csv_path)
    return get_param(reloaded, key, default)


# ==================== WPS-M-CLS1: plural annotation source keys ====================


@pytest.mark.unit
@pytest.mark.parametrize("key", PLURAL_KEYS)
def test_plural_annotation_source_key_registered(key: str) -> None:
    """Test that each plural annotation-source key is registered under classification."""
    assert _registry_row(key)["Stage"] == "classification"


@pytest.mark.unit
@pytest.mark.parametrize("key", PLURAL_KEYS)
def test_plural_annotation_source_roundtrips_comma_joined(tmp_path: Path, key: str) -> None:
    """Test that a multi-select of sources survives GUI->CSV->reload as a comma string."""
    selections = ["Preprocessed - Raw_Denoised", "Raw"]
    result = _roundtrip(tmp_path / "processing_parameters.csv", key, selections, "")
    assert result == "Preprocessed - Raw_Denoised,Raw"


@pytest.mark.unit
@pytest.mark.parametrize("key", PLURAL_KEYS)
def test_plural_annotation_source_empty_roundtrips_to_default(tmp_path: Path, key: str) -> None:
    """Test that an empty selection reloads as the empty default (empty-safe read)."""
    result = _roundtrip(tmp_path / "processing_parameters.csv", key, [], "")
    assert result == ""


@pytest.mark.unit
def test_classification_page_uses_plural_not_singular_source_keys() -> None:
    """Test that the classification page references the plural keys and no singular orphan."""
    src = _PAGE.read_text(encoding="utf-8")
    for plural in PLURAL_KEYS:
        assert plural in src, f"page should reference plural key {plural}"
    for singular in SINGULAR_ORPHANS:
        # The plural keys are a superset string of the singular ones, so strip
        # the plural occurrences before checking for a bare singular reference.
        stripped = src.replace(f"{singular}s", "")
        assert singular not in stripped, f"page should not reference singular orphan {singular}"


# ==================== WPS-M-CLS2: single model-type key ====================


@pytest.mark.unit
def test_cls_model_type_registered() -> None:
    """Test that the canonical model-type key is registered under classification."""
    assert _registry_row("cls_model_type")["Stage"] == "classification"


@pytest.mark.unit
def test_cls_model_type_roundtrips(tmp_path: Path) -> None:
    """Test that a chosen classifier type survives GUI->CSV->reload verbatim."""
    result = _roundtrip(tmp_path / "processing_parameters.csv", "cls_model_type", "xgboost", "random_forest")
    assert result == "xgboost"


@pytest.mark.unit
def test_cls_model_type_default_when_unset(tmp_path: Path) -> None:
    """Test that an absent model-type key falls back to the random_forest default."""
    save_params_csv(tmp_path / "processing_parameters.csv", [], backup=False)
    reloaded = load_params_csv(tmp_path / "processing_parameters.csv")
    assert get_param(reloaded, "cls_model_type", "random_forest") == "random_forest"


@pytest.mark.unit
def test_classification_page_uses_only_cls_model_type() -> None:
    """Test that the classification page uses cls_model_type and never the classify_type duplicate."""
    src = _PAGE.read_text(encoding="utf-8")
    assert "cls_model_type" in src
    assert "classify_type" not in src


# ==================== WPS-M-CLS3: classification_model_dir ====================


@pytest.mark.unit
def test_classification_model_dir_registered() -> None:
    """Test that classification_model_dir is registered under the classification stage."""
    row = _registry_row("classification_model_dir")
    assert row["Stage"] == "classification"
    assert row["Value"] == "models/classification"


@pytest.mark.unit
def test_classification_model_dir_roundtrips(tmp_path: Path) -> None:
    """Test that a custom bundled-model dir survives GUI->CSV->reload verbatim."""
    custom = "models/bundled_classifiers"
    result = _roundtrip(
        tmp_path / "processing_parameters.csv", "classification_model_dir", custom, "models/classification"
    )
    assert result == custom


@pytest.mark.unit
def test_classification_model_dir_default_when_unset(tmp_path: Path) -> None:
    """Test that an absent model-dir key falls back to the bundled default path."""
    result = _roundtrip(tmp_path / "processing_parameters.csv", "classification_model_dir", "", "models/classification")
    assert result == "models/classification"
