"""Round-trip tests for Phase-2 MEDIUM Features-stage widget<->param-CSV keys.

Covers WPS-M-FEAT1 (cp_neighbor_mask) and WPS-M-FEAT2 (feat_compartment_encoding,
feat_mask_type).

Decision (per the remediation plan's DECISION POLICY): none of these keys are
wired/removed in this change because doing so would be net-new behavior or would
delete live UI (see deferred_decisions in the agent summary). These tests prove
the keys round-trip GUI->CSV->reload->get_param so the persistence contract holds
regardless of the deferred wiring decision.

The widget code is too coupled to Streamlit to drive directly, so the round-trip
is exercised through bfs2.config.params_io (the same path collectors/save use).
"""

from __future__ import annotations

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import (
    ensure_default_params,
    get_param,
    load_params_csv,
    update_params_in_csv,
)


def _persist_reload(tmp_path, updates: dict[str, str]) -> dict[str, str]:
    """Persist updates as the collectors would and reload from disk."""
    csv_path = tmp_path / "processing_parameters.csv"
    ensure_default_params(csv_path)
    update_params_in_csv(csv_path, updates)
    return load_params_csv(csv_path)


# --------------------------------------------------------------------------- #
# WPS-M-FEAT1: cp_neighbor_mask
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_cp_neighbor_mask_registered_in_defaults():
    """Test that cp_neighbor_mask has a DEFAULT_PARAMS row (mode-A heal)."""
    by_key = {r["Parameter"]: r for r in DEFAULT_PARAMS}
    assert "cp_neighbor_mask" in by_key
    assert by_key["cp_neighbor_mask"]["Stage"] == "features"


@pytest.mark.unit
def test_cp_neighbor_mask_roundtrips_selected_value(tmp_path):
    """Test that cp_neighbor_mask selectbox value survives GUI->CSV->reload."""
    params = _persist_reload(tmp_path, {"cp_neighbor_mask": "Nuclei"})
    assert get_param(params, "cp_neighbor_mask", "Same as primary") == "Nuclei"


@pytest.mark.unit
def test_cp_neighbor_mask_empty_falls_back_to_default(tmp_path):
    """Test that an empty cp_neighbor_mask value resolves to the canonical default."""
    params = _persist_reload(tmp_path, {"cp_neighbor_mask": ""})
    assert get_param(params, "cp_neighbor_mask", "Same as primary") == "Same as primary"


@pytest.mark.unit
def test_cp_neighbor_mask_derived_path_pattern_roundtrip(tmp_path):
    """Test that the runner-consumed derived keys round-trip alongside the selector.

    cp_neighbor_mask drives resolution of cp_neighbor_mask_path /
    cp_neighbor_mask_pattern in the Features page; those derived keys are the ones
    the runner reads (batch_processor.process_features_cellprofiler), so they must
    persist too.
    """
    params = _persist_reload(
        tmp_path,
        {
            "cp_neighbor_mask": "Cell",
            "cp_neighbor_mask_path": "segmentation/cell",
            "cp_neighbor_mask_pattern": "*_cell.tif",
        },
    )
    assert get_param(params, "cp_neighbor_mask", "Same as primary") == "Cell"
    assert get_param(params, "cp_neighbor_mask_path", "") == "segmentation/cell"
    assert get_param(params, "cp_neighbor_mask_pattern", "") == "*_cell.tif"


# --------------------------------------------------------------------------- #
# WPS-M-FEAT2: feat_compartment_encoding, feat_mask_type
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_feat_compartment_encoding_registered_in_defaults():
    """Test that feat_compartment_encoding has a DEFAULT_PARAMS row."""
    by_key = {r["Parameter"]: r for r in DEFAULT_PARAMS}
    assert "feat_compartment_encoding" in by_key
    assert by_key["feat_compartment_encoding"]["Stage"] == "features"


@pytest.mark.unit
def test_feat_compartment_encoding_roundtrips(tmp_path):
    """Test that feat_compartment_encoding survives GUI->CSV->reload."""
    params = _persist_reload(tmp_path, {"feat_compartment_encoding": "Separate tables per compartment"})
    assert (
        get_param(params, "feat_compartment_encoding", "Column prefix (nuclei_Area, cyto_Area)")
        == "Separate tables per compartment"
    )


@pytest.mark.unit
def test_feat_mask_type_registered_in_defaults():
    """Test that feat_mask_type has a DEFAULT_PARAMS row."""
    by_key = {r["Parameter"]: r for r in DEFAULT_PARAMS}
    assert "feat_mask_type" in by_key
    assert by_key["feat_mask_type"]["Stage"] == "features"


@pytest.mark.unit
def test_feat_mask_type_roundtrips(tmp_path):
    """Test that feat_mask_type survives GUI->CSV->reload."""
    params = _persist_reload(tmp_path, {"feat_mask_type": "cell"})
    assert get_param(params, "feat_mask_type", "nuclei") == "cell"
