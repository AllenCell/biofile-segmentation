"""WPS Phase-2 cleanup tests (M-CLS1, M-CLS2).

These tests assert the Phase-2 classification-key cleanup:

* M-CLS1 — the singular ``cls_annotation_image_source`` /
           ``cls_annotation_mask_source`` orphans are gone from the registry
           and the classification collector; the canonical plural
           ``cls_annotation_*_sources`` keys still round-trip.
* M-CLS2 — ``classify_type`` is collapsed into the canonical
           ``cls_model_type``: it is removed from the registry, and the
           ``migrate_params_csv`` rename-heal copies a legacy
           ``classify_type`` value into ``cls_model_type`` (preserving a
           deliberate user choice such as ``xgboost``).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import (
    get_param,
    load_params_csv,
    migrate_params_csv,
    save_params_csv,
)
from bfs2.ui.streamlit_app import widget_collectors

_PARAM_NAMES = {p["Parameter"] for p in DEFAULT_PARAMS}


class _FakeSessionState(dict):
    """Minimal stand-in for streamlit's SessionStateProxy (dict-like)."""


def _collect_classification(session: dict) -> dict[str, str]:
    fake = _FakeSessionState(session)
    fake.setdefault("params", {})
    with patch.object(widget_collectors, "st", MagicMock(session_state=fake)):
        return widget_collectors.collect_classification_widgets()


# ---------------------------------------------------------------------------
# M-CLS2 — classify_type collapsed into cls_model_type
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestClassifyTypeCollapse:
    def test_classify_type_removed_from_registry(self) -> None:
        assert "classify_type" not in _PARAM_NAMES
        # canonical replacement remains
        assert "cls_model_type" in _PARAM_NAMES

    def test_classify_type_not_emitted_by_collector(self) -> None:
        # Seed both keys in session; only the canonical key may survive because
        # classify_type was dropped from the collector's key list.
        emitted = _collect_classification({"classify_type": "xgboost", "cls_model_type": "random_forest"})
        assert "classify_type" not in emitted
        assert emitted["cls_model_type"] == "random_forest"


    def test_migrate_removes_deregistered_widget_params(self, tmp_path: Path) -> None:
        """Deregistered keys are healed out of existing CSVs; kept keys survive."""
        csv_path = tmp_path / "old.csv"
        save_params_csv(
            csv_path,
            [
                {"Parameter": "track_save_csv", "Value": "True", "Stage": "track", "Description": ""},
                {"Parameter": "feat_workers", "Value": "2", "Stage": "features", "Description": ""},
                {"Parameter": "track_mitosis_detection", "Value": "False", "Stage": "track", "Description": ""},
            ],
            backup=False,
        )
        migrate_params_csv(csv_path)
        params = load_params_csv(csv_path)
        assert "track_save_csv" not in params
        assert "feat_workers" not in params
        # still registered (read by the tune-tracking sweep harness) — value preserved
        assert params["track_mitosis_detection"] == "False"

    def test_migrate_collapses_legacy_xgboost_into_cls_model_type(self, tmp_path: Path) -> None:
        # Legacy CSV carries classify_type=xgboost and no explicit cls_model_type.
        csv_path = tmp_path / "old.csv"
        save_params_csv(
            csv_path,
            [{"Parameter": "classify_type", "Value": "xgboost", "Stage": "classification", "Description": ""}],
            backup=False,
        )
        migrate_params_csv(csv_path)
        params = load_params_csv(csv_path)
        # legacy key dropped, deliberate choice preserved under canonical key
        assert "classify_type" not in params
        assert params["cls_model_type"] == "xgboost"

    def test_migrate_default_does_not_clobber_xgboost_choice(self, tmp_path: Path) -> None:
        # cls_model_type still at its default must inherit the user's choice.
        csv_path = tmp_path / "old.csv"
        save_params_csv(
            csv_path,
            [
                {"Parameter": "classify_type", "Value": "xgboost", "Stage": "classification", "Description": ""},
                {
                    "Parameter": "cls_model_type",
                    "Value": "random_forest",
                    "Stage": "classification",
                    "Description": "",
                },
            ],
            backup=False,
        )
        migrate_params_csv(csv_path)
        params = load_params_csv(csv_path)
        assert "classify_type" not in params
        assert get_param(params, "cls_model_type", "random_forest") == "xgboost"

    def test_migrate_preserves_explicit_cls_model_type(self, tmp_path: Path) -> None:
        # An explicit non-default cls_model_type must NOT be overwritten by the
        # legacy classify_type value.
        csv_path = tmp_path / "old.csv"
        save_params_csv(
            csv_path,
            [
                {"Parameter": "classify_type", "Value": "random_forest", "Stage": "classification", "Description": ""},
                {"Parameter": "cls_model_type", "Value": "xgboost", "Stage": "classification", "Description": ""},
            ],
            backup=False,
        )
        migrate_params_csv(csv_path)
        params = load_params_csv(csv_path)
        assert "classify_type" not in params
        assert params["cls_model_type"] == "xgboost"


# ---------------------------------------------------------------------------
# M-CLS1 — singular cls source orphans removed
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSingularSourceOrphansRemoved:
    @pytest.mark.parametrize("key", ["cls_annotation_image_source", "cls_annotation_mask_source"])
    def test_singular_source_not_in_registry(self, key: str) -> None:
        assert key not in _PARAM_NAMES

    @pytest.mark.parametrize("key", ["cls_annotation_image_source", "cls_annotation_mask_source"])
    def test_singular_source_not_emitted_by_collector(self, key: str) -> None:
        # Even when seeded in session, the singular orphan must not be collected
        # because it was removed from the collector's key list.
        emitted = _collect_classification({key: "S0"})
        assert key not in emitted

    @pytest.mark.parametrize("key", ["cls_annotation_image_sources", "cls_annotation_mask_sources"])
    def test_plural_source_in_registry(self, key: str) -> None:
        assert key in _PARAM_NAMES

    @pytest.mark.parametrize("key", ["cls_annotation_image_sources", "cls_annotation_mask_sources"])
    def test_plural_source_emitted_by_collector(self, key: str) -> None:
        emitted = _collect_classification({key: "S0|S1"})
        assert emitted[key] == "S0|S1"

    @pytest.mark.parametrize("key", ["cls_annotation_image_sources", "cls_annotation_mask_sources"])
    def test_plural_source_roundtrips(self, tmp_path: Path, key: str) -> None:
        csv_path = tmp_path / "params.csv"
        save_params_csv(
            csv_path,
            [{"Parameter": key, "Value": "S0|S1", "Stage": "classification", "Description": ""}],
            backup=False,
        )
        params = load_params_csv(csv_path)
        assert get_param(params, key, "") == "S0|S1"
