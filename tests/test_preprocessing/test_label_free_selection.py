"""Tests for label-free compartment selection (torch-free, runs in CI)."""

from __future__ import annotations

import pytest

from bfs2.preprocessing.label_free_selection import select_models_to_run


def _models():
    # The filter is type-agnostic; sentinel values stand in for LabelFreeConfig.
    return {"nuclei": object(), "cell": object()}


@pytest.mark.unit
def test_both_returns_all_models():
    models = _models()
    assert select_models_to_run(models, "both") == models


@pytest.mark.unit
def test_nuclei_only_drops_cell():
    assert set(select_models_to_run(_models(), "nuclei")) == {"nuclei"}


@pytest.mark.unit
def test_cell_only_drops_nuclei():
    assert set(select_models_to_run(_models(), "cell")) == {"cell"}


@pytest.mark.unit
def test_case_and_whitespace_insensitive():
    assert set(select_models_to_run(_models(), "  Nuclei ")) == {"nuclei"}


@pytest.mark.unit
def test_falsey_or_all_selection_runs_all():
    models = _models()
    assert select_models_to_run(models, "") == models
    assert select_models_to_run(models, None) == models
    assert select_models_to_run(models, "both") == models
    assert select_models_to_run(models, "all") == models


@pytest.mark.unit
def test_unknown_selection_raises():
    with pytest.raises(ValueError, match="Valid values"):
        select_models_to_run(_models(), "bogus")
    with pytest.raises(ValueError):
        select_models_to_run(_models(), "nucleus")  # typo


@pytest.mark.unit
def test_single_discovered_model():
    models = {"nuclei": object()}
    assert set(select_models_to_run(models, "cell")) == set()
    assert set(select_models_to_run(models, "nuclei")) == {"nuclei"}
