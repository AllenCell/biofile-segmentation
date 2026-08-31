"""A long eval must resume, not restart, after an interruption.

`scripts/eval_models.py` runs 25 3D stacks per (condition, model) across 16
combinations — many hours. Without resume, an interruption at hour nine restarts
from zero, which is exactly what turned one killed run into a total loss of
completed work.

`eval_metrics.csv` is the resume marker because it is written only after a
combination finishes: a run killed mid-combination leaves no file and is redone
rather than half-trusted.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "eval_models", Path(__file__).resolve().parents[2] / "scripts" / "eval_models.py"
)
eval_models = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(eval_models)
completed_volume_ap = eval_models.completed_volume_ap
eval_fingerprint = eval_models.eval_fingerprint

_ROWS = "mode,iou_threshold,average_precision\nvolume,0.5,0.81\nvolume,0.75,0.62\n"


@pytest.mark.unit
def test_a_finished_combination_is_skipped_and_its_ap_recovered(tmp_path):
    """Test that a completed combination returns its AP instead of re-running."""
    csv_path = tmp_path / "eval_metrics.csv"
    csv_path.write_text(_ROWS)

    assert completed_volume_ap(csv_path) == {"0.5": 0.81, "0.75": 0.62}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("missing", None),
        ("empty", ""),
        ("header only", "mode,iou_threshold,average_precision\n"),
        ("truncated mid-row", "mode,iou_threshold,average_precision\nvolume,0.5,\n"),
        ("foreign columns", "a,b\n1,2\n"),
    ],
)
def test_an_unfinished_or_unreadable_result_is_re_run(tmp_path, name, content):
    """Test that anything short of a complete result re-runs the combination.

    Resuming on a truncated file would silently publish a partial AP as final,
    which is worse than paying for the re-run.
    """
    csv_path = tmp_path / "eval_metrics.csv"
    if content is not None:
        csv_path.write_text(content)

    assert completed_volume_ap(csv_path) is None, name


@pytest.mark.unit
def test_force_re_runs_a_finished_combination(tmp_path):
    """Test that --force overrides the resume marker."""
    csv_path = tmp_path / "eval_metrics.csv"
    csv_path.write_text(_ROWS)

    assert completed_volume_ap(csv_path, force=True) is None


@pytest.mark.unit
def test_slice_rows_do_not_count_as_a_finished_volume_eval(tmp_path):
    """Test that only volume-mode rows satisfy the resume marker.

    Training writes a slice-mode eval_metrics.csv next to each model; treating
    one as a finished 3D evaluation would skip the very work being asked for.
    """
    csv_path = tmp_path / "eval_metrics.csv"
    csv_path.write_text("mode,iou_threshold,average_precision\nslice,0.5,0.60\n")

    assert completed_volume_ap(csv_path) is None


class _Args:
    """Stands in for the argparse namespace the fingerprint reads."""

    mask_suffix = "_C0_T0001_cp_masks.tif"
    image_suffix = ".tif"
    nuclei_suffix = "_C1_T0001.tif"
    cell_suffix = "_C0_T0001.tif"
    channel = 0
    compartment = "cell"
    anisotropy = 1.0
    eval_max_volumes = 0


def _fp(tmp_path, **over):
    kw = {"model_path": str(tmp_path / "model.ckpt"), "image_dir": "/img", "masks_dir": "/gt", "n_stacks": 25}
    kw.update(over)
    return eval_models.eval_fingerprint(args=_Args(), **kw)


def _seed(tmp_path, fingerprint):
    (tmp_path / "eval_metrics.csv").write_text(_ROWS)
    (tmp_path / "eval_inputs.json").write_text(__import__("json").dumps(fingerprint, indent=2, sort_keys=True))
    return tmp_path / "eval_metrics.csv"


@pytest.mark.unit
def test_matching_inputs_resume(tmp_path):
    """Test that an unchanged combination is still skipped once fingerprinted."""
    (tmp_path / "model.ckpt").write_bytes(b"weights")
    fp = _fp(tmp_path)
    csv_path = _seed(tmp_path, fp)

    assert completed_volume_ap(csv_path, fp) == {"0.5": 0.81, "0.75": 0.62}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "override"),
    [
        ("different model", {"model_path": "/other/model.ckpt"}),
        ("different condition images", {"image_dir": "/img_raw"}),
        ("different GT masks", {"masks_dir": "/gt2"}),
        ("different stack count", {"n_stacks": 24}),
    ],
)
def test_changed_inputs_force_a_re_run(tmp_path, name, override):
    """Test that anything which changes the numbers invalidates the stored AP.

    Publishing a previous run's AP under new inputs is the failure this guards.
    """
    (tmp_path / "model.ckpt").write_bytes(b"weights")
    csv_path = _seed(tmp_path, _fp(tmp_path))

    assert completed_volume_ap(csv_path, _fp(tmp_path, **override)) is None, name


@pytest.mark.unit
def test_a_retrained_checkpoint_at_the_same_path_invalidates_the_result(tmp_path):
    """Test that overwriting the model in place is detected.

    Re-running `bfs train` writes the checkpoint back to the same path, so a
    path-only key would keep serving the previous model's AP.
    """
    model = tmp_path / "model.ckpt"
    model.write_bytes(b"weights")
    csv_path = _seed(tmp_path, _fp(tmp_path))

    model.write_bytes(b"different weights, same path")
    assert completed_volume_ap(csv_path, _fp(tmp_path)) is None


@pytest.mark.unit
def test_a_result_without_a_sidecar_is_re_run(tmp_path):
    """Test that an unverifiable pre-fingerprint result is not trusted."""
    (tmp_path / "model.ckpt").write_bytes(b"weights")
    (tmp_path / "eval_metrics.csv").write_text(_ROWS)  # no eval_inputs.json

    assert completed_volume_ap(tmp_path / "eval_metrics.csv", _fp(tmp_path)) is None
