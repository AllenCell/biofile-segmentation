"""Tests for label-free request wiring and batch success honesty (Issue #234)."""

from __future__ import annotations

import pytest

from bfs2.preprocessing.orchestrator import _batch_success, _skipped_enabled_stages
from bfs2.ui.streamlit_app.pages.preprocessing import build_label_free_request_kwargs


@pytest.mark.unit
def test_build_label_free_request_kwargs_uses_configured_model_dir():
    """Issue #234: a user-configured label_free_model_dir must reach the request."""
    params = {
        "label_free_enabled": "true",
        "label_free_backend": "tensorrt",
        "label_free_model_dir": "/data/custom/labelfree_models",
        "lf_model_variant": "v2",
    }

    kwargs = build_label_free_request_kwargs(params)

    assert kwargs["label_free_model_dir"] == "/data/custom/labelfree_models"
    assert kwargs["label_free_enabled"] is True
    assert kwargs["label_free_backend"] == "tensorrt"
    assert kwargs["label_free_model_variant"] == "v2"


@pytest.mark.unit
def test_build_label_free_request_kwargs_defaults_when_unset():
    """Falls back to the request default model dir when params omit it."""
    kwargs = build_label_free_request_kwargs({})

    assert kwargs["label_free_model_dir"] == "models/labelfree"
    assert kwargs["label_free_enabled"] is False
    assert kwargs["label_free_backend"] == "pytorch"
    assert kwargs["label_free_model_variant"] == ""


@pytest.mark.unit
def test_skipped_enabled_stages_flags_skipped_label_free():
    """Issue #234: an enabled LF stage that never ran is reported as skipped."""
    expected = ["extraction", "label_free_prediction"]
    stages_run = ["extraction"]

    skipped = _skipped_enabled_stages(expected, stages_run)

    assert skipped == ["label_free_prediction"]


@pytest.mark.unit
def test_skipped_enabled_stages_empty_when_all_ran():
    """No skipped stages when every enabled stage executed."""
    expected = ["extraction", "z_attenuation", "label_free_prediction"]
    stages_run = ["extraction", "z_attenuation", "label_free_prediction"]

    assert _skipped_enabled_stages(expected, stages_run) == []


@pytest.mark.unit
def test_batch_success_false_when_enabled_label_free_skipped():
    """Issue #234: enabling label-free but never running it -> success=False."""
    success, skipped = _batch_success(["extraction"], label_free_enabled=True, stages_run=["extraction"])

    assert success is False
    assert skipped == ["label_free_prediction"]


@pytest.mark.unit
def test_batch_success_true_when_all_enabled_stages_ran():
    """All enabled stages ran (label-free off) -> success=True, nothing skipped."""
    success, skipped = _batch_success(
        ["extraction", "z_attenuation"], label_free_enabled=False, stages_run=["extraction", "z_attenuation"]
    )

    assert success is True
    assert skipped == []
