"""Round-trip tests for the Features-stage widget<->param-CSV sync fixes.

Covers WPS-H10 (feat_skip_if_exists canonical key), WPS-H11 (feat_mask_sets
JSON blob + feat_csv_compression), and WPS-L-TYPO (crop_enabled, not crop_enable).

The widget code is too coupled to Streamlit to drive directly, so we exercise
the persistence round-trip through bfs2.config.params_io and the pure mask-set
(de)serialization helpers extracted from the Features page.
"""

from __future__ import annotations

import pytest

from bfs2.config.params_io import (
    deserialize_mask_sets,
    ensure_default_params,
    get_param,
    load_params_csv,
    serialize_mask_sets,
    update_params_in_csv,
)


def _persist_reload(tmp_path, updates: dict[str, str]) -> dict[str, str]:
    """Persist updates as the collectors would and reload from disk."""
    csv_path = tmp_path / "processing_parameters.csv"
    ensure_default_params(csv_path)
    update_params_in_csv(csv_path, updates)
    return load_params_csv(csv_path)


# --------------------------------------------------------------------------- #
# WPS-H10: feat_skip_if_exists canonical key
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_feat_skip_if_exists_roundtrips_true(tmp_path):
    """Test that feat_skip_if_exists=true survives GUI->CSV->reload."""
    params = _persist_reload(tmp_path, {"feat_skip_if_exists": "true"})
    assert get_param(params, "feat_skip_if_exists", False) is True


@pytest.mark.unit
def test_feat_skip_if_exists_roundtrips_false(tmp_path):
    """Test that feat_skip_if_exists=false survives GUI->CSV->reload."""
    params = _persist_reload(tmp_path, {"feat_skip_if_exists": "false"})
    assert get_param(params, "feat_skip_if_exists", False) is False


@pytest.mark.unit
def test_feat_skip_if_exists_reaches_batch_processor_skip_logic(tmp_path):
    """Test that the persisted key drives batch_processor's skip_if_exists read.

    Mirrors bfs2/features/batch_processor.py:2374 exactly.
    """
    params = _persist_reload(tmp_path, {"feat_skip_if_exists": "true"})
    skip_if_exists = str(params.get("feat_skip_if_exists", "False")).lower() in ("true", "1", "yes")
    assert skip_if_exists is True

    params_off = _persist_reload(tmp_path, {"feat_skip_if_exists": "false"})
    skip_off = str(params_off.get("feat_skip_if_exists", "False")).lower() in ("true", "1", "yes")
    assert skip_off is False


@pytest.mark.unit
def test_feat_skip_existing_orphan_key_not_in_defaults(tmp_path):
    """Test that the orphan feat_skip_existing key is gone; only canonical remains."""
    csv_path = tmp_path / "processing_parameters.csv"
    params = ensure_default_params(csv_path)
    assert "feat_skip_if_exists" in params
    assert "feat_skip_existing" not in params


# --------------------------------------------------------------------------- #
# WPS-H11: feat_mask_sets JSON blob + feat_csv_compression
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_serialize_deserialize_mask_sets_roundtrip():
    """Test that mask-set tuples round-trip through the JSON helpers."""
    sets = [
        ("segmented/S0", "*_cp_masks*.tif", "nuclei"),
        ("tracked", "*_tracked*.tif", "cell"),
    ]
    blob = serialize_mask_sets(sets)
    assert deserialize_mask_sets(blob) == sets


@pytest.mark.unit
def test_serialize_mask_sets_empty_is_empty_string():
    """Test that an empty selection serializes to an empty (CSV-safe) string."""
    assert serialize_mask_sets([]) == ""


@pytest.mark.unit
def test_deserialize_mask_sets_blank_and_malformed_return_empty():
    """Test that blank/malformed blobs deserialize to an empty list."""
    assert deserialize_mask_sets("") == []
    assert deserialize_mask_sets("   ") == []
    assert deserialize_mask_sets("not json{") == []
    assert deserialize_mask_sets("[1, 2, 3]") == []  # not dicts


@pytest.mark.unit
def test_deserialize_mask_sets_supplies_defaults_for_missing_fields():
    """Test that missing pattern/label fall back to defaults; missing dir skipped."""
    blob = '[{"dir": "segmented"}, {"pattern": "*.tif", "label": "cell"}]'
    result = deserialize_mask_sets(blob)
    assert result == [("segmented", "*.tif", "nuclei")]


@pytest.mark.unit
def test_feat_mask_sets_json_roundtrips_through_csv(tmp_path):
    """Test that feat_mask_sets JSON survives GUI->CSV->reload and rehydrates."""
    sets = [("segmented", "*_cp_masks*.tif", "nuclei"), ("tracked", "*.tif", "cell")]
    blob = serialize_mask_sets(sets)
    params = _persist_reload(tmp_path, {"feat_mask_sets": blob, "feat_masks_count": "2"})
    assert deserialize_mask_sets(get_param(params, "feat_mask_sets", "")) == sets
    assert get_param(params, "feat_masks_count", 0) == 2


@pytest.mark.unit
def test_feat_mask_sets_registered_in_defaults(tmp_path):
    """Test that the H11 blob/count/compression keys are registered."""
    csv_path = tmp_path / "processing_parameters.csv"
    params = ensure_default_params(csv_path)
    assert "feat_mask_sets" in params
    assert "feat_masks_count" in params
    assert "feat_csv_compression" in params


@pytest.mark.unit
def test_feat_csv_compression_roundtrips(tmp_path):
    """Test that feat_csv_compression survives GUI->CSV->reload."""
    params = _persist_reload(tmp_path, {"feat_csv_compression": "gzip"})
    assert get_param(params, "feat_csv_compression", "none") == "gzip"


@pytest.mark.unit
def test_feat_csv_compression_default_is_none(tmp_path):
    """Test that an unset/empty compression reads back the registered default."""
    csv_path = tmp_path / "processing_parameters.csv"
    params = ensure_default_params(csv_path)
    assert get_param(params, "feat_csv_compression", "none") == "none"


# --------------------------------------------------------------------------- #
# WPS-L-TYPO: crop_enabled (not crop_enable)
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_crop_enabled_roundtrips(tmp_path):
    """Test that crop_enabled (registry key) round-trips, not the crop_enable typo."""
    params = _persist_reload(tmp_path, {"crop_enabled": "true"})
    # The page now reads crop_enabled — confirm the value is retrievable.
    assert get_param(params, "crop_enabled", False) is True
    # The old typo key was never persisted and must not exist.
    assert "crop_enable" not in params


@pytest.mark.unit
def test_crop_enable_typo_reads_default_only(tmp_path):
    """Test that reading the typo key returns only the default (proves the bug)."""
    params = _persist_reload(tmp_path, {"crop_enabled": "true"})
    # crop_enable (typo) is absent -> always default False, regardless of crop_enabled.
    assert get_param(params, "crop_enable", False) is False


@pytest.mark.unit
def test_feat_memory_limit_reaches_the_gpu_feature_loop():
    """feat_memory_limit is registered and has a GUI widget, but the GPU loop was called
    with a hardcoded mem_budget_gb=None, so the configured budget did nothing."""
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[2] / "bfs2" / "features" / "batch_processor.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_run_gpu_features_flat"
    ]
    assert calls, "expected the GPU feature loop to be invoked"
    for call in calls:
        budget = next((kw.value for kw in call.keywords if kw.arg == "mem_budget_gb"), None)
        assert budget is not None, "_run_gpu_features_flat must receive mem_budget_gb"
        assert not (isinstance(budget, ast.Constant) and budget.value is None), (
            "mem_budget_gb must come from feat_memory_limit, not a hardcoded None"
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("8", 8.0),
        ("8.5", 8.5),
        ("  12  ", 12.0),
        ("", None),
        ("   ", None),
        ("abc", None),
        ("0", None),
        ("-4", None),
        ("nan", None),
        ("inf", None),
        ("-inf", None),
        ("Infinity", None),
    ],
)
def test_parse_mem_budget_gb_accepts_only_finite_positive_values(raw, expected):
    """float() accepts "nan"/"inf" and both survive a truthiness check, but the GPU loop
    casts the budget with int(), where they raise and abort the whole features stage."""
    from bfs2.features.batch_processor import _parse_mem_budget_gb

    assert _parse_mem_budget_gb({"feat_memory_limit": raw}) == expected


@pytest.mark.unit
def test_parse_mem_budget_gb_handles_missing_params_and_key():
    from bfs2.features.batch_processor import _parse_mem_budget_gb

    assert _parse_mem_budget_gb(None) is None
    assert _parse_mem_budget_gb({}) is None
