"""N30 — the tuner must not score a failed stage run as a success.

Three defects in ``bfs2.tuning.runner``:

* ``ok = returncode == 0 and "succeeded" in stdout`` — the batch *failure*
  summary is ``Batch Complete: 0/3 succeeded, 3 failed``, so the substring test
  passes on a run that processed nothing;
* ``--no-gpu`` is not a spelling Fire accepts, so every combo of a CPU sweep
  died with exit 2 before the stage ran;
* each combo's scratch dir was reused, so a combo that produced no output was
  scored against the previous sweep's results.
"""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.tuning.runner import _default_stage_runner, run_grid

pytestmark = pytest.mark.unit

# The real summary line printed by BFS2Console.batch when every file failed.
FAILURE_SUMMARY = "============\nBatch Complete: 0/3 succeeded, 3 failed\n============\n"
SUCCESS_SUMMARY = "============\nBatch Complete: 3/3 succeeded, 0 failed\n============\n"


def _fake_run(monkeypatch, *, returncode, stdout="", stderr=""):
    """Capture the argv `_default_stage_runner` builds and fake the subprocess."""
    seen = {}

    def fake(cmd, **kwargs):
        seen["cmd"] = cmd
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(subprocess, "run", fake)
    return seen


def _write_mask(output_dir, scene, tp, n_objects):
    d = output_dir / "segmented" / "FixedOffsetCorrected_Denoised_Crop_3d_flows" / scene
    d.mkdir(parents=True, exist_ok=True)
    vol = np.zeros((4, 16, 16), dtype=np.uint16)
    flat = vol.reshape(-1)
    flat[1 : n_objects + 1] = np.arange(1, n_objects + 1, dtype=np.uint16)
    tifffile.imwrite(str(d / f"{scene}_C1_T{tp:04d}_cp_masks.tif"), vol, photometric="minisblack")


def _base_csv(tmp_path):
    base = tmp_path / "base.csv"
    pd.DataFrame([["seg_nuclei_min_size", "100", "segment", "d"]]).to_csv(base, header=False, index=False)
    return base


# --------------------------------------------------------------------------
# Success detection
# --------------------------------------------------------------------------


def test_failed_run_printing_the_failure_summary_is_not_ok(monkeypatch):
    """Test that '0/3 succeeded, 3 failed' with a nonzero exit is a failure."""
    _fake_run(monkeypatch, returncode=1, stdout=FAILURE_SUMMARY)

    ok, tail = _default_stage_runner("p.csv", "d.csv", "segment", "/out", True)

    assert ok is False
    assert "3 failed" in tail


def test_stage_runner_uses_the_given_cli_command(monkeypatch):
    """Test that a caller can name the interpreter's CLI instead of a `bfs` on PATH."""
    seen = _fake_run(monkeypatch, returncode=0)

    _default_stage_runner("p.csv", "d.csv", "segment", "/out", True, command=["python", "-m", "bfs2.cli_entry"])

    assert seen["cmd"][:4] == ["python", "-m", "bfs2.cli_entry", "batch"]


def test_successful_run_is_ok(monkeypatch):
    """Test that a zero exit is reported as success."""
    _fake_run(monkeypatch, returncode=0, stdout=SUCCESS_SUMMARY)

    ok, _tail = _default_stage_runner("p.csv", "d.csv", "segment", "/out", True)

    assert ok is True


def test_success_does_not_depend_on_the_word_succeeded(monkeypatch):
    """Test that a clean exit whose stdout lacks 'succeeded' still counts.

    Project-only stage runs print ``Batch Complete: 3 file(s) over 1 stage(s)``
    — no ``succeeded`` anywhere — and were previously scored as failures.
    """
    _fake_run(monkeypatch, returncode=0, stdout="Batch Complete: 3 file(s) over 1 stage(s)\n")

    ok, _tail = _default_stage_runner("p.csv", "d.csv", "segment", "/out", True)

    assert ok is True


@pytest.mark.parametrize("stdout", [FAILURE_SUMMARY, SUCCESS_SUMMARY, "", "no summary printed at all"])
@pytest.mark.parametrize("returncode", [0, 1, 2])
def test_ok_tracks_the_exit_code_and_nothing_else(monkeypatch, returncode, stdout):
    """Test that stdout never influences the verdict, for either exit polarity.

    A real failed batch no longer reaches this function with ``returncode == 0``:
    ``bfs2.cli_entry.main`` exits with the console command's return value, and
    ``BFS2CLI.batch`` returns 1 whenever a file failed (see
    ``tests/test_cli_exit_code.py``). The scratch-dir reset below is the second
    line of defence for anything that still slips through.
    """
    _fake_run(monkeypatch, returncode=returncode, stdout=stdout)

    ok, _tail = _default_stage_runner("p.csv", "d.csv", "segment", "/out", True)

    assert ok is (returncode == 0)


def test_timeout_is_reported_as_failure(monkeypatch):
    """Test that a hung combo fails rather than propagating."""

    def boom(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 5)

    monkeypatch.setattr(subprocess, "run", boom)

    ok, tail = _default_stage_runner("p.csv", "d.csv", "segment", "/out", True, timeout=5)

    assert ok is False
    assert "timed out" in tail


# --------------------------------------------------------------------------
# GPU flag spelling
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("gpu", "expected"), [(True, "--gpu=True"), (False, "--gpu=False")])
def test_gpu_flag_uses_a_spelling_fire_accepts(monkeypatch, gpu, expected):
    """Test that both polarities use ``--gpu=<bool>``, never bare ``--no-gpu``."""
    seen = _fake_run(monkeypatch, returncode=0, stdout=SUCCESS_SUMMARY)

    _default_stage_runner("p.csv", "d.csv", "segment", "/out", gpu)

    assert expected in seen["cmd"]
    assert "--no-gpu" not in seen["cmd"]


def test_gpu_flag_is_parsed_back_to_a_bool_by_fire(tmp_path, monkeypatch):
    """Test that Fire actually binds the emitted flag to the right bool.

    Asserting on the argv alone would not catch a spelling Fire rejects, which
    is exactly how ``--no-gpu`` survived.
    """
    fire = pytest.importorskip("fire")
    seen = _fake_run(monkeypatch, returncode=0, stdout=SUCCESS_SUMMARY)

    class _Console:
        def batch(self, params_csv, dataset_csv, stages="segment", output_dir=".", gpu=True):
            return gpu

    for gpu in (True, False):
        _default_stage_runner("p.csv", "d.csv", "segment", "/out", gpu)
        argv = seen["cmd"][1:]  # drop the "bfs" program name
        assert fire.Fire(_Console, command=argv) is gpu


# --------------------------------------------------------------------------
# Scratch-dir isolation
# --------------------------------------------------------------------------


def test_failed_combo_is_not_scored_against_a_previous_sweeps_output(tmp_path):
    """Test that stale scratch output cannot make a failed combo look good.

    The first sweep leaves masks in ``combo_000``; the second sweep's stage run
    fails and writes nothing. Reusing the directory scored the old masks.
    """
    base = _base_csv(tmp_path)
    dataset = tmp_path / "ds.csv"
    dataset.write_text("path\n/fake\n")
    scratch_root = tmp_path / "scratch"

    def good(params_csv, dataset_csv, stage, output_dir, gpu):
        from pathlib import Path

        _write_mask(Path(output_dir), "s_S0", 1, 9)
        return True, ""

    first = run_grid(
        base_params_csv=base,
        dataset_csv=dataset,
        stage="segment",
        combos=[{"seg_nuclei_min_size": "50"}],
        metric="num_objects",
        scratch_root=scratch_root,
        gpu=False,
        stage_runner=good,
    )
    assert first[0].ok is True and first[0].metric == 9.0

    def silently_produces_nothing(params_csv, dataset_csv, stage, output_dir, gpu):
        return True, ""  # claims success, writes no masks (the N29 exit-0 case)

    second = run_grid(
        base_params_csv=base,
        dataset_csv=dataset,
        stage="segment",
        combos=[{"seg_nuclei_min_size": "50"}],
        metric="num_objects",
        scratch_root=scratch_root,
        gpu=False,
        stage_runner=silently_produces_nothing,
    )
    assert second[0].ok is False
    assert "scoring failed" in second[0].error


def test_scratch_dir_is_rebuilt_not_appended_to(tmp_path):
    """Test that leftovers from an earlier run are removed before the stage runs."""
    base = _base_csv(tmp_path)
    dataset = tmp_path / "ds.csv"
    dataset.write_text("path\n/fake\n")
    scratch_root = tmp_path / "scratch"
    stale = scratch_root / "combo_000" / "leftover.txt"
    stale.parent.mkdir(parents=True)
    stale.write_text("from a previous sweep")

    seen = {}

    def runner(params_csv, dataset_csv, stage, output_dir, gpu):
        from pathlib import Path

        seen["stale_present"] = (Path(output_dir) / "leftover.txt").exists()
        _write_mask(Path(output_dir), "s_S0", 1, 2)
        return True, ""

    run_grid(
        base_params_csv=base,
        dataset_csv=dataset,
        stage="segment",
        combos=[{"seg_nuclei_min_size": "50"}],
        metric="num_objects",
        scratch_root=scratch_root,
        gpu=False,
        stage_runner=runner,
    )

    assert seen["stale_present"] is False


def test_scratch_reset_preserves_the_reused_preprocess_symlink(tmp_path):
    """Test that clearing the scratch dir re-creates the preprocessed/ link.

    ``shutil.rmtree`` must unlink the symlink, not delete the shared source tree
    behind it — that would destroy the very inputs the sweep reuses.
    """
    base = _base_csv(tmp_path)
    dataset = tmp_path / "ds.csv"
    dataset.write_text("path\n/fake\n")
    preprocessed = tmp_path / "project" / "preprocessed"
    (preprocessed / "SceneA").mkdir(parents=True)
    (preprocessed / "SceneA" / "vol.tif").write_text("payload")
    scratch_root = tmp_path / "scratch"

    def runner(params_csv, dataset_csv, stage, output_dir, gpu):
        from pathlib import Path

        _write_mask(Path(output_dir), "s_S0", 1, 3)
        return True, ""

    for _ in range(2):
        run_grid(
            base_params_csv=base,
            dataset_csv=dataset,
            stage="segment",
            combos=[{"seg_nuclei_min_size": "50"}],
            metric="num_objects",
            scratch_root=scratch_root,
            reuse_preprocess=preprocessed,
            gpu=False,
            stage_runner=runner,
        )

    link = scratch_root / "combo_000" / "preprocessed"
    assert link.is_symlink()
    assert (preprocessed / "SceneA" / "vol.tif").read_text() == "payload"


def test_symlinked_combo_dir_is_replaced_not_followed_into_stale_output(tmp_path):
    """Test that a symlinked combo scratch dir is unlinked before the stage runs.

    ``shutil.rmtree`` refuses to recurse through a symlink and ``ignore_errors``
    swallowed the failure, so ``mkdir(exist_ok=True)`` followed the surviving link
    and the combo ran against the previous sweep's leftovers in the link target.
    """
    base = _base_csv(tmp_path)
    dataset = tmp_path / "ds.csv"
    dataset.write_text("path\n/fake\n")
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    stale_target = tmp_path / "elsewhere"
    stale_target.mkdir()
    (stale_target / "leftover.txt").write_text("from a previous sweep")
    (scratch_root / "combo_000").symlink_to(stale_target.resolve(), target_is_directory=True)

    seen = {}

    def runner(params_csv, dataset_csv, stage, output_dir, gpu):
        from pathlib import Path

        out = Path(output_dir)
        seen["stale_present"] = (out / "leftover.txt").exists()
        seen["is_symlink"] = out.is_symlink()
        _write_mask(out, "s_S0", 1, 5)
        return True, ""

    results = run_grid(
        base_params_csv=base,
        dataset_csv=dataset,
        stage="segment",
        combos=[{"seg_nuclei_min_size": "50"}],
        metric="num_objects",
        scratch_root=scratch_root,
        gpu=False,
        stage_runner=runner,
    )

    assert results[0].ok is True and results[0].metric == 5.0
    assert seen["stale_present"] is False
    assert seen["is_symlink"] is False
    # The link target is untouched — the reset unlinks, it does not delete through.
    assert (stale_target / "leftover.txt").read_text() == "from a previous sweep"


def test_a_plain_file_squatting_on_the_combo_path_is_removed(tmp_path):
    """Test that a non-directory at the combo path is cleared, not left to break mkdir."""
    base = _base_csv(tmp_path)
    dataset = tmp_path / "ds.csv"
    dataset.write_text("path\n/fake\n")
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    (scratch_root / "combo_000").write_text("not a directory")

    def runner(params_csv, dataset_csv, stage, output_dir, gpu):
        from pathlib import Path

        _write_mask(Path(output_dir), "s_S0", 1, 4)
        return True, ""

    results = run_grid(
        base_params_csv=base,
        dataset_csv=dataset,
        stage="segment",
        combos=[{"seg_nuclei_min_size": "50"}],
        metric="num_objects",
        scratch_root=scratch_root,
        gpu=False,
        stage_runner=runner,
    )

    assert results[0].ok is True and results[0].metric == 4.0
    assert (scratch_root / "combo_000").is_dir()


def test_an_unclearable_scratch_dir_fails_the_combo_instead_of_scoring_stale_output(tmp_path, monkeypatch):
    """Test that a failed reset is recorded as a combo failure, never suppressed.

    ``ignore_errors=True`` turned "could not clear the scratch dir" into silence,
    which is the exact condition the reset exists to prevent.
    """
    import shutil as _shutil

    base = _base_csv(tmp_path)
    dataset = tmp_path / "ds.csv"
    dataset.write_text("path\n/fake\n")
    scratch_root = tmp_path / "scratch"
    stale = scratch_root / "combo_000"
    stale.mkdir(parents=True)
    _write_mask(stale, "s_S0", 1, 99)

    def boom(path, *args, ignore_errors=False, **kwargs):
        # Mimics the real rmtree: ignore_errors=True swallows the failure, which
        # is how the stale masks below used to end up being scored.
        if ignore_errors:
            return
        raise PermissionError("cannot remove combo_000")

    monkeypatch.setattr(_shutil, "rmtree", boom)

    results = run_grid(
        base_params_csv=base,
        dataset_csv=dataset,
        stage="segment",
        combos=[{"seg_nuclei_min_size": "50"}],
        metric="num_objects",
        scratch_root=scratch_root,
        gpu=False,
        stage_runner=lambda *_a: (True, ""),
    )

    assert results[0].ok is False
    # Emphatically not 99.0 — that is the previous sweep's mask still sitting there.
    assert results[0].metric is None
    assert "cannot remove combo_000" in results[0].error
