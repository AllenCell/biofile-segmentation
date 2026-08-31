"""A failed GPU feature task must fail the run, not shrink the table (#680).

Before this, `_run_gpu_features_flat` wrote one `[warn]` line and returned a results
dict with no entry for the task -- byte-for-byte what a scene containing no objects
looks like. One observed run combined 13 of 25 scenes and exited 0.
"""

import pytest

pd = pytest.importorskip("pandas")

from bfs2.features.batch_processor import FeatureTaskFailure  # noqa: E402


def _raise_injected_failure(*args, **kwargs):
    """Module-level so it survives pickling into a worker process."""
    raise RuntimeError("injected task failure")


@pytest.mark.unit
def test_failure_record_carries_enough_to_identify_the_task():
    """Test the record names the scene, compartment and timepoint, not just an error."""
    f = FeatureTaskFailure(scene_idx=3, scene_id="B2_2", comp_label="nuclei", timepoint=17, error="RuntimeError: boom")
    assert f.scene_idx == 3
    assert f.scene_id == "B2_2"
    assert f.comp_label == "nuclei"
    assert f.timepoint == 17
    assert "RuntimeError" in f.error


@pytest.mark.unit
def test_empty_task_list_returns_the_two_tuple():
    """Test the early-exit path honours the (results, failures) contract.

    Regression guard: the early return used to be a bare `{}`, so unpacking it at the
    single call site would raise instead of yielding an empty failure list.
    """
    from bfs2.features.batch_processor import _run_gpu_features_flat

    run = _run_gpu_features_flat(
        tasks=[], gpu_devices=[], gpu_slots_per_device=1, workers=1, prefetch=None, mem_budget_gb=None
    )
    assert run.results == {}
    assert run.failures == []
    # Still unpacks positionally, so existing call sites keep working.
    results, failures = run
    assert results == {} and failures == []


@pytest.mark.unit
def test_a_failed_task_is_recorded_rather_than_only_logged(monkeypatch, capsys):
    """Test that a raising task lands in `failures`, not just on stderr.

    Drives the real queue with one task whose worker raises, so the recording happens
    through the production code path rather than a reimplementation of it.
    """
    import bfs2.features.batch_processor as bp

    monkeypatch.setattr(bp, "process_timepoint", _raise_injected_failure)
    monkeypatch.setattr(bp, "estimate_tp_bytes", lambda *a, **k: 1024)
    monkeypatch.setattr(bp, "is_stop_requested", lambda *a, **k: False)

    task = (
        "S0",  # scene_id
        0,  # scene_idx
        "nuclei",  # comp_label
        0,  # comp_idx
        7,  # timepoint
        {},  # raw_args
        {},  # mask_args
        [0],  # channels
        [],  # gpu_metrics
        False,  # gpu
        1,  # channel_threads
        False,  # free_gpu_between_tp
        "nuclei",  # mask_type
        1.0,  # voxel_um3
        1.0,  # voxel_xy_um
        1.0,  # voxel_z_um
        "",  # source_suffix
    )
    run = bp._run_gpu_features_flat(
        tasks=[task], gpu_devices=[], gpu_slots_per_device=1, workers=1, prefetch=1, mem_budget_gb=1.0
    )

    assert run.results == {}, "a failed task must contribute no rows"
    assert len(run.failures) == 1, "the failure must be recorded, not discarded"
    only = run.failures[0]
    assert only.scene_idx == 0
    assert only.comp_label == "nuclei"
    assert only.timepoint == 7
    assert "injected task failure" in only.error
    assert "Task failed" in capsys.readouterr().err, "the stderr warning should remain too"


@pytest.mark.unit
def test_abort_helper_raises_naming_every_failed_task():
    """Test the guard that runs before per-scene assembly, not after it.

    Placement matters as much as the check: aggregating first would already have
    written partial `_scene_tmp_*.csv` files and run the whole CP stage on input known
    to be incomplete, and a scene with one failed and one successful timepoint has a
    non-empty `primary_dfs`, so it would pass assembly looking healthy.
    """
    from bfs2.features.batch_processor import _abort_on_gpu_task_failures

    _abort_on_gpu_task_failures([])  # no failures -> no raise

    failures = [
        FeatureTaskFailure(scene_idx=1, scene_id="B2_2", comp_label="nuclei", timepoint=4, error="RuntimeError: a"),
        FeatureTaskFailure(scene_idx=2, scene_id="B2_3", comp_label="nuclei", timepoint=9, error="ValueError: b"),
    ]
    with pytest.raises(RuntimeError) as exc:
        _abort_on_gpu_task_failures(failures)
    msg = str(exc.value)
    assert "2 GPU feature task(s) failed" in msg
    assert "B2_2" in msg and "t=4" in msg
    assert "B2_3" in msg and "t=9" in msg
    assert "re-run feature extraction" in msg, "must state the recovery step"


@pytest.mark.unit
def test_abort_message_truncates_a_large_failure_list():
    """Test the message stays readable when most of a run failed."""
    from bfs2.features.batch_processor import _abort_on_gpu_task_failures

    failures = [
        FeatureTaskFailure(scene_idx=i, scene_id=f"S{i}", comp_label="nuclei", timepoint=0, error="boom")
        for i in range(25)
    ]
    with pytest.raises(RuntimeError, match="and 15 more"):
        _abort_on_gpu_task_failures(failures)
