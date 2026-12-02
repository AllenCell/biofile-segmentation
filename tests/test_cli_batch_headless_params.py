"""Unit tests for the headless `bfs batch` parameter contract.

Headless reads parameters through `require_param`, which raises when a CSV cell is
missing OR empty, and a stage that raises poison-pills its file out of every later
stage. The GUI instead reads through `_get_param(params, key, default)`. Three keys
diverged, so features/classify/postprocess could not run headless at all:

- `classify_use_gpu` was never registered in DEFAULT_PARAMS -> classify always raised.
- `feat_input_source` / `post_manifest_name` are registered but seeded empty, and the
  GUI computes both at runtime -> features/postprocess raised unless the user had
  opened the corresponding page.

`test_post_segmentation_require_params_are_registered_with_nonempty_defaults` is the
standing guard: it re-derives the required keys from the CLI source so a new
`require_param("...")` on these stages cannot reintroduce the failure.
"""

from __future__ import annotations

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.stages import PIPELINE_STAGES
from bfs2.tuning.analyze import discover_required_params

_POST_SEGMENTATION_STAGES = ("features", "classify", "plugins", "postprocess")


def _registered_params() -> dict[str, str]:
    return {p["Parameter"]: str(p["Value"]) for p in DEFAULT_PARAMS}


@pytest.mark.unit
def test_classify_use_gpu_is_registered_with_gpu_on_by_default():
    """The classify stage requires this key; the adapter defaults it to True."""
    registered = _registered_params()
    assert "classify_use_gpu" in registered
    assert registered["classify_use_gpu"].lower() == "true"


@pytest.mark.unit
def test_classify_use_gpu_is_filed_under_the_classification_stage():
    entry = next(p for p in DEFAULT_PARAMS if p["Parameter"] == "classify_use_gpu")
    assert entry["Stage"] == "classification"


@pytest.mark.unit
def test_post_segmentation_require_params_are_registered_with_nonempty_defaults():
    """Every `require_param` key on the post-segmentation stages must be satisfiable
    from a CSV, or headless aborts before the stage does any work.

    Conditional keys count too: `discover_required_params` infers "conditional" from
    indentation, so a `require_param` nested in a dict literal (as most `post_*` keys
    are) is reported conditional even though it always executes. `post_manifest_name`
    was exactly that shape.
    """
    required = discover_required_params()
    offenders: list[tuple[str, str, str]] = []
    registered = _registered_params()
    for stage in _POST_SEGMENTATION_STAGES:
        for key in required[stage]:
            if key not in registered:
                offenders.append((stage, key, "<not in DEFAULT_PARAMS>"))
            elif not registered[key].strip():
                offenders.append((stage, key, "<empty default>"))
    assert offenders == [], f"require_param keys headless cannot satisfy: {offenders}"


@pytest.mark.unit
def test_discover_required_params_covers_every_pipeline_stage():
    """Guards the PIPELINE_STAGES consolidation: analyze.py derives its stage list
    from bfs2.cli, so a stage added there must show up here."""
    assert set(discover_required_params()) == set(PIPELINE_STAGES)


@pytest.mark.unit
def test_pipeline_stages_is_the_documented_canonical_order():
    assert PIPELINE_STAGES == (
        "preprocess",
        "segment",
        "features",
        "classify",
        "profiling",
        "track",
        "plugins",
        "postprocess",
    )
