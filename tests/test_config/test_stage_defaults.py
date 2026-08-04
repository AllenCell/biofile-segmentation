"""One canonical stage list and one default, shared by every layer.

Five call sites used to restate `--stages` with four different values, so whether
`postprocess` ran depended on which layer supplied the default: `bfs batch` omitted it,
the .bat wrappers included it, and the Beaker spec omitted it *and* `classify`.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

from bfs2.config.stages import (
    DEFAULT_BATCH_STAGES,
    DEFAULT_WORKFLOW_STAGES,
    PIPELINE_STAGES,
    PROJECT_CHECKPOINT_STEM,
    PROJECT_SCOPED_STAGES,
)

pytestmark = pytest.mark.unit


def test_pipeline_stages_is_the_documented_order():
    assert PIPELINE_STAGES == (
        "preprocess",
        "segment",
        "features",
        "classify",
        "track",
        "plugins",
        "postprocess",
    )


@pytest.mark.parametrize("default", [DEFAULT_BATCH_STAGES, DEFAULT_WORKFLOW_STAGES])
def test_defaults_are_valid_and_canonically_ordered(default):
    selected = default.split(",")
    assert set(selected) <= set(PIPELINE_STAGES)
    assert selected == [s for s in PIPELINE_STAGES if s in set(selected)]


def test_raw_cli_default_keeps_plugins_and_postprocess_opt_in():
    """A bare `bfs batch` must not write OME-Zarr the caller didn't ask for."""
    selected = set(DEFAULT_BATCH_STAGES.split(","))
    assert "plugins" not in selected
    assert "postprocess" not in selected


def test_workflow_default_runs_through_packaging_but_not_classify():
    """classify needs a trained phenotype classifier, so the plate workflow leaves it out.

    plugins IS included: the workflow already packages OME-Zarr, and omitting it meant a
    plugin configured in the GUI never ran from the wrappers.
    """
    selected = set(DEFAULT_WORKFLOW_STAGES.split(","))
    assert "postprocess" in selected
    assert "plugins" in selected
    assert "classify" not in selected


def test_project_scoped_stages_are_a_subset_of_the_pipeline():
    assert PROJECT_SCOPED_STAGES <= set(PIPELINE_STAGES)


def test_per_file_stages_are_the_remainder():
    assert set(PIPELINE_STAGES) - PROJECT_SCOPED_STAGES == {"preprocess", "segment"}


def test_project_checkpoint_stem_cannot_collide_with_a_file_stem():
    """Scene folder stems are `{stem}_S{n}`; the sentinel must not look like one."""
    assert PROJECT_CHECKPOINT_STEM.startswith("__")


@pytest.mark.parametrize(
    ("module_path", "attr"),
    [
        ("bfs2.cli", "batch"),
        ("bfs2.cli_entry", "run"),
    ],
)
def test_cli_surfaces_use_the_shared_default(module_path, attr):
    import importlib

    module = importlib.import_module(module_path)
    cls = module.BFS2CLI if module_path == "bfs2.cli" else module.BFS2Console
    sig = inspect.signature(getattr(cls, attr))
    assert sig.parameters["stages"].default == DEFAULT_BATCH_STAGES


def test_beaker_spec_default_is_a_valid_stage_list():
    """Cloud runs stay classify-free (no trained model in the container by default)."""
    from bfs2.beaker.spec_generator import BeakerJobConfig

    selected = BeakerJobConfig().stages.split(",")
    assert set(selected) <= set(PIPELINE_STAGES)
    assert "classify" not in selected


def test_standalone_script_mirror_matches_the_registry(monkeypatch):
    """scripts/process_and_train.py restates these to stay import-free; they must agree."""
    # syspath_prepend, not sys.path.insert: a bare insert outlives the test and can
    # shadow later imports that share a name with something under scripts/.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import process_and_train as pat

    assert pat.CANONICAL_STAGE_ORDER == PIPELINE_STAGES
    assert pat.DEFAULT_WORKFLOW_STAGES == DEFAULT_WORKFLOW_STAGES
    assert pat._parser().get_default("stages") == DEFAULT_WORKFLOW_STAGES
