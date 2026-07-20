"""Tests for compartment_encoding forwarding: CSV -> FeatureRequest -> feat_params.

Verifies the M-FEAT2 forwarding chain that lets the headless/UI run path reach
``batch_processor``'s per-compartment sidecar emitter:

    CSV ``feat_compartment_encoding``
      -> ``FeatureRequest.compartment_encoding``
      -> api ``feat_params["feat_compartment_encoding"]``
      -> value ``batch_processor`` reads via ``get_param``.

The default encoding ("Column prefix ...") must remain a no-op end-to-end.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.config.params_io import get_param
from bfs2.types import FeatureRequest

DEFAULT_ENCODING = "Column prefix (nuclei_Area, cyto_Area)"
SEPARATE_ENCODING = "Separate tables per compartment"


def _make_request(output_dir: Path, **kwargs) -> FeatureRequest:
    """Build a FeatureRequest with an absolute output_dir so __post_init__ passes."""
    return FeatureRequest(output_dir=output_dir, **kwargs)


def _build_feat_params(request: FeatureRequest) -> dict:
    """Mirror the feat_params dict construction in ``bfs2.api.run_features``.

    Only the keys exercised by this forwarding test are reproduced; the value
    comes through the same ``getattr`` path the real code uses.
    """
    return {
        "split_by_scene": getattr(request, "split_by_scene", False),
        "feat_compartment_encoding": getattr(request, "compartment_encoding", DEFAULT_ENCODING),
        "include_metadata": getattr(request, "include_metadata", True),
    }


@pytest.mark.unit
def test_feature_request_compartment_encoding_default_is_column_prefix(tmp_path):
    """FeatureRequest defaults compartment_encoding to the column-prefix (no-op) value."""
    request = _make_request(tmp_path)
    assert request.compartment_encoding == DEFAULT_ENCODING


@pytest.mark.unit
def test_csv_separate_encoding_flows_to_feature_request(tmp_path):
    """A CSV feat_compartment_encoding="Separate..." reaches FeatureRequest.compartment_encoding."""
    params = {"feat_compartment_encoding": SEPARATE_ENCODING}

    # Mirror the features.py / pipeline_actions.py construction path.
    request = _make_request(
        tmp_path,
        compartment_encoding=get_param(params, "feat_compartment_encoding", DEFAULT_ENCODING),
    )

    assert request.compartment_encoding == SEPARATE_ENCODING


@pytest.mark.unit
def test_separate_encoding_flows_into_feat_params_dict(tmp_path):
    """FeatureRequest.compartment_encoding forwards into api feat_params under the CSV key."""
    request = _make_request(tmp_path, compartment_encoding=SEPARATE_ENCODING)

    feat_params = _build_feat_params(request)

    assert feat_params["feat_compartment_encoding"] == SEPARATE_ENCODING


@pytest.mark.unit
def test_batch_processor_reads_separate_encoding_from_feat_params(tmp_path):
    """The value batch_processor reads (get_param on feat_params) trips the 'separate' gate."""
    request = _make_request(tmp_path, compartment_encoding=SEPARATE_ENCODING)
    feat_params = _build_feat_params(request)

    # This is exactly how _emit_separate_compartment_tables reads the value.
    enc = str(get_param(feat_params, "feat_compartment_encoding", DEFAULT_ENCODING))

    assert "separate" in enc.lower()


@pytest.mark.unit
def test_default_encoding_is_noop_end_to_end(tmp_path):
    """At the default encoding the whole chain is a no-op (sidecar gate stays closed)."""
    params = {}  # CSV missing key -> get_param returns default

    request = _make_request(
        tmp_path,
        compartment_encoding=get_param(params, "feat_compartment_encoding", DEFAULT_ENCODING),
    )
    feat_params = _build_feat_params(request)
    enc = str(get_param(feat_params, "feat_compartment_encoding", DEFAULT_ENCODING))

    assert request.compartment_encoding == DEFAULT_ENCODING
    assert feat_params["feat_compartment_encoding"] == DEFAULT_ENCODING
    # batch_processor's gate: "separate" not in enc.lower() -> no sidecars emitted.
    assert "separate" not in enc.lower()
