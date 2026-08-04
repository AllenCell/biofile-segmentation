"""`bfs batch` must dispatch each stage once at its natural scope.

Modelled on `tests/test_pipeline_page_delegation.py::
test_run_full_pipeline_calls_each_action_exactly_once`, the GUI's regression test for
the identical bug. `bfs2/ui/streamlit_app/pages/pipeline.py` was rewritten to call each
stage once because looping file_infos x stages re-ran whole-project work N times;
`bfs2/cli.py::batch` was still the old shape.

features/classify/track/plugins/postprocess all operate on the project root, and the
features output name carries no scene, so per-file dispatch made N passes overwrite
each other and re-encoded the whole project once per position.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from bfs2.cli import BFS2CLI
from bfs2.config.params_io import ensure_default_params
from bfs2.config.stages import PROJECT_SCOPED_STAGES
from bfs2.utils.checkpoint import write_checkpoint


def _project(tmp_path: Path, n_files: int = 24) -> tuple[Path, Path, Path]:
    params = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(params)
    paths = []
    for i in range(n_files):
        raw = tmp_path / f"pos{i:03d}.nd2"
        raw.write_bytes(b"")
        paths.append(str(raw))
    filelist = tmp_path / "file_list.csv"
    pd.DataFrame({"path": paths, "scene_index": [0] * n_files, "selected": [True] * n_files}).to_csv(
        filelist, index=False
    )
    return params, filelist, tmp_path / "project"


def _run(tmp_path, monkeypatch, stages: str, n_files: int = 24, result=None, **batch_kwargs):
    params, filelist, out = _project(tmp_path, n_files)
    cli = BFS2CLI()
    calls: list[dict] = []

    def fake_run_batch_pipeline(**kwargs):
        calls.append(kwargs)
        return {"success": True} if result is None else result

    monkeypatch.setattr(cli, "_run_batch_pipeline", fake_run_batch_pipeline)
    code = cli.batch(str(params), str(filelist), stages=stages, output_dir=str(out), gpu=False, **batch_kwargs)
    return code, calls, out


def _counts(calls: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for call in calls:
        for stage in call["stages"]:
            counts[stage] = counts.get(stage, 0) + 1
    return counts


@pytest.mark.unit
def test_project_scoped_stages_dispatch_once_regardless_of_row_count(tmp_path, monkeypatch):
    """The original bug: 24 rows meant 24 feature extractions and 24 OME-Zarr passes."""
    stages = ",".join(["preprocess", "segment", *sorted(PROJECT_SCOPED_STAGES)])
    code, calls, _ = _run(tmp_path, monkeypatch, stages, n_files=24)

    counts = _counts(calls)
    assert code == 0
    for stage in PROJECT_SCOPED_STAGES:
        assert counts[stage] == 1, f"{stage} must run once, saw {counts[stage]}"


@pytest.mark.unit
def test_per_file_stages_still_dispatch_per_file(tmp_path, monkeypatch):
    code, calls, _ = _run(tmp_path, monkeypatch, "preprocess,segment,features", n_files=24)

    counts = _counts(calls)
    assert code == 0
    assert counts["preprocess"] == 24
    assert counts["segment"] == 24
    assert counts["features"] == 1


@pytest.mark.unit
def test_project_scoped_call_uses_global_params_not_row_overrides(tmp_path, monkeypatch):
    """Per-row columns are position-specific; applying row 0's crop box or timepoint
    window to a whole-project pass would be silently wrong."""
    params, filelist, out = _project(tmp_path, n_files=3)
    df = pd.read_csv(filelist)
    df["tp_start"] = [5, 0, 0]
    df["crop_z_min"] = [11, 0, 0]
    df.to_csv(filelist, index=False)

    cli = BFS2CLI()
    calls: list[dict] = []
    monkeypatch.setattr(cli, "_run_batch_pipeline", lambda **kwargs: (calls.append(kwargs), {"success": True})[1])
    assert cli.batch(str(params), str(filelist), stages="features", output_dir=str(out), gpu=False) == 0

    from bfs2.config.params_io import load_params_csv

    global_params = load_params_csv(params)
    feature_params = calls[0]["params"]
    # Row 0 carried tp_start=5 / crop_z_min=11; the project pass must see the CSV values.
    # tp_start exists only as a per-row column, so it must be absent entirely.
    assert "tp_start" not in feature_params
    assert feature_params["crop_z_min"] == global_params["crop_z_min"] != "11"


@pytest.mark.unit
def test_project_scoped_call_passes_empty_input_path(tmp_path, monkeypatch):
    """These blocks never read input_path; empty makes a future regression loud."""
    _, calls, _ = _run(tmp_path, monkeypatch, "features", n_files=3)
    assert calls[0]["input_path"] == ""


@pytest.mark.unit
def test_masks_hint_seeded_from_the_segment_artifact(tmp_path, monkeypatch):
    params, filelist, out = _project(tmp_path, n_files=2)
    scene_dir = out / "segmented" / "Raw_Denoised_3d_flows" / "pos000_S0"
    scene_dir.mkdir(parents=True)

    cli = BFS2CLI()
    calls: list[dict] = []

    def fake_run_batch_pipeline(**kwargs):
        calls.append(kwargs)
        if kwargs["stages"] == ["segment"]:
            return {"success": True, "masks_path": scene_dir}
        return {"success": True}

    monkeypatch.setattr(cli, "_run_batch_pipeline", fake_run_batch_pipeline)
    assert cli.batch(str(params), str(filelist), stages="segment,track", output_dir=str(out), gpu=False) == 0

    track_call = next(c for c in calls if c["stages"] == ["track"])
    assert track_call["masks_path_hint"] == scene_dir


@pytest.mark.unit
def test_classify_predictions_fan_out_to_the_later_per_file_stages(tmp_path, monkeypatch):
    """track reads predictions_path_hint for phenotype splitting."""
    params, filelist, out = _project(tmp_path, n_files=2)
    predictions = out / "classification" / "predictions.csv"

    cli = BFS2CLI()
    calls: list[dict] = []

    def fake_run_batch_pipeline(**kwargs):
        calls.append(kwargs)
        if kwargs["stages"] == ["classify"]:
            return {"success": True, "predictions_path": predictions}
        return {"success": True}

    monkeypatch.setattr(cli, "_run_batch_pipeline", fake_run_batch_pipeline)
    assert cli.batch(str(params), str(filelist), stages="classify,track", output_dir=str(out), gpu=False) == 0

    track_call = next(c for c in calls if c["stages"] == ["track"])
    assert track_call["predictions_path_hint"] == predictions


@pytest.mark.unit
def test_project_scoped_failure_does_not_poison_the_per_file_stages(tmp_path, monkeypatch):
    """Adding to failed_files would cancel segmentation for every position because
    feature extraction failed."""
    params, filelist, out = _project(tmp_path, n_files=3)
    cli = BFS2CLI()
    calls: list[dict] = []

    def fake_run_batch_pipeline(**kwargs):
        calls.append(kwargs)
        return False if kwargs["stages"] == ["features"] else {"success": True}

    monkeypatch.setattr(cli, "_run_batch_pipeline", fake_run_batch_pipeline)
    code = cli.batch(str(params), str(filelist), stages="features,segment", output_dir=str(out), gpu=False)

    assert code == 1, "a failed project stage must fail the run"
    assert _counts(calls)["segment"] == 3, "per-file stages must still run"


@pytest.mark.unit
def test_project_scoped_checkpoint_is_written_under_the_project_stem(tmp_path, monkeypatch):
    _, _, out = _run(tmp_path, monkeypatch, "features", n_files=3)
    markers = sorted(p.name for p in (out / ".checkpoints" / "features").glob("*.done"))
    assert len(markers) == 1
    assert markers[0].startswith("__project__")


@pytest.mark.unit
def test_appending_positions_invalidates_the_project_checkpoint(tmp_path, monkeypatch):
    """A bare per-stage marker made an incremental rerun (same output dir, positions
    appended) report SKIPPED and silently leave the new positions unprocessed."""
    params, filelist, out = _project(tmp_path, n_files=3)
    cli = BFS2CLI()
    calls: list[dict] = []
    monkeypatch.setattr(cli, "_run_batch_pipeline", lambda **kwargs: (calls.append(kwargs), {"success": True})[1])

    assert cli.batch(str(params), str(filelist), stages="features", output_dir=str(out), gpu=False) == 0
    assert len(calls) == 1

    # Same command, two more positions in the file list.
    df = pd.read_csv(filelist)
    extra = tmp_path / "pos099.nd2"
    extra.write_bytes(b"")
    pd.concat([df, pd.DataFrame({"path": [str(extra)], "scene_index": [0], "selected": [True]})]).to_csv(
        filelist, index=False
    )
    assert cli.batch(str(params), str(filelist), stages="features", output_dir=str(out), gpu=False) == 0

    assert len(calls) == 2, "a changed file list must re-run the stage"


@pytest.mark.unit
def test_unchanged_filelist_still_skips_on_rerun(tmp_path, monkeypatch):
    params, filelist, out = _project(tmp_path, n_files=3)
    cli = BFS2CLI()
    calls: list[dict] = []
    monkeypatch.setattr(cli, "_run_batch_pipeline", lambda **kwargs: (calls.append(kwargs), {"success": True})[1])

    for _ in range(2):
        assert cli.batch(str(params), str(filelist), stages="features", output_dir=str(out), gpu=False) == 0

    assert len(calls) == 1, "an unchanged rerun must still resume"


@pytest.mark.unit
def test_project_scoped_stage_is_skipped_when_already_checkpointed(tmp_path, monkeypatch):
    params, filelist, out = _project(tmp_path, n_files=3)
    from bfs2.cli import _batch_checkpoint_stem, _project_checkpoint_stem

    infos = [{"checkpoint_stem": _batch_checkpoint_stem(f"pos{i:03d}", "0")} for i in range(3)]
    write_checkpoint(out, "features", _project_checkpoint_stem(infos))

    cli = BFS2CLI()
    calls: list[dict] = []
    monkeypatch.setattr(cli, "_run_batch_pipeline", lambda **kwargs: (calls.append(kwargs), {"success": True})[1])
    assert cli.batch(str(params), str(filelist), stages="features", output_dir=str(out), gpu=False) == 0

    assert calls == []


@pytest.mark.unit
def test_stale_per_file_checkpoint_does_not_skip_a_project_scoped_stage(tmp_path, monkeypatch):
    """Old per-file markers record runs that produced nothing; the stage must re-run
    once under the new key."""
    params, filelist, out = _project(tmp_path, n_files=3)
    write_checkpoint(out, "features", "pos000_S0")

    cli = BFS2CLI()
    calls: list[dict] = []
    monkeypatch.setattr(cli, "_run_batch_pipeline", lambda **kwargs: (calls.append(kwargs), {"success": True})[1])
    assert cli.batch(str(params), str(filelist), stages="features", output_dir=str(out), gpu=False) == 0

    assert len(calls) == 1


@pytest.mark.unit
def test_project_scoped_stages_are_rejected_with_multiple_shards(tmp_path, monkeypatch):
    """Every replica would write the same features table and the same OME-Zarr."""
    code, calls, _ = _run(tmp_path, monkeypatch, "features", n_files=4, shard_index=0, num_shards=2)
    assert code == 1
    assert calls == []


@pytest.mark.unit
def test_sharding_still_works_for_the_per_file_stages(tmp_path, monkeypatch):
    code, calls, _ = _run(tmp_path, monkeypatch, "preprocess,segment", n_files=4, shard_index=0, num_shards=2)
    assert code == 0
    assert _counts(calls) == {"preprocess": 2, "segment": 2}


@pytest.mark.unit
def test_stages_are_reordered_into_canonical_pipeline_order(tmp_path, monkeypatch):
    """batch() dispatches one stage per _run_batch_pipeline call, so the canonical block
    order inside that function never applies — `--stages track,classify` ran tracking
    first and silently produced no phenotype splitting."""
    _, calls, _ = _run(tmp_path, monkeypatch, "postprocess,track,classify,segment", n_files=1)

    assert [call["stages"][0] for call in calls] == ["segment", "classify", "track", "postprocess"]


@pytest.mark.unit
def test_duplicate_stages_collapse_to_one_dispatch(tmp_path, monkeypatch, capsys):
    _, calls, _ = _run(tmp_path, monkeypatch, "features,classify,features", n_files=2)

    assert [call["stages"][0] for call in calls] == ["features", "classify"]
    assert "over 2 stage(s)" in capsys.readouterr().out


@pytest.mark.unit
def test_unknown_stage_is_still_rejected(tmp_path, monkeypatch, capsys):
    code, calls, _ = _run(tmp_path, monkeypatch, "preprocess,bogus", n_files=1)

    assert code == 1
    assert calls == []
    assert "unknown stage(s): bogus" in capsys.readouterr().out


@pytest.mark.unit
def test_plugins_stage_checkpoints_nothing_when_none_selected(tmp_path, capsys):
    """A stock CSV leaves plugin_selected empty. Skipping silently wrote a completion
    checkpoint, so the stage never ran again once the CSV was fixed.

    It must NOT be a hard failure either: plugins is in DEFAULT_WORKFLOW_STAGES, so a
    plate with no plugins configured is a normal run.
    """
    params, filelist, out = _project(tmp_path, n_files=2)
    cli = BFS2CLI()

    code = cli.batch(str(params), str(filelist), stages="plugins", output_dir=str(out), gpu=False)

    assert code == 0
    assert not (out / ".checkpoints" / "plugins").exists()
    captured = capsys.readouterr().out
    assert "plugin_selected" in captured


@pytest.mark.unit
def test_editing_params_invalidates_the_checkpoint(tmp_path, monkeypatch):
    """A checkpoint recorded under different params must not skip the stage.

    Checkpoints carried no config hash, so a stage that once completed was skipped on
    every re-run regardless of what the CSV now said.
    """
    params, filelist, out = _project(tmp_path, n_files=1)
    cli = BFS2CLI()
    calls: list[dict] = []
    monkeypatch.setattr(cli, "_run_batch_pipeline", lambda **kw: (calls.append(kw), {"success": True})[1])

    first = cli.batch(str(params), str(filelist), stages="track", output_dir=str(out), gpu=False)
    assert first == 0 and len(calls) == 1

    # Same params: the checkpoint is honoured and the stage is skipped.
    cli.batch(str(params), str(filelist), stages="track", output_dir=str(out), gpu=False)
    assert len(calls) == 1

    # Edit a tracking parameter: the stage must run again.
    text = params.read_text()
    assert "track_max_gap_dist," in text
    params.write_text(text.replace("track_max_gap_dist,100.0", "track_max_gap_dist,55.0"))
    cli.batch(str(params), str(filelist), stages="track", output_dir=str(out), gpu=False)
    assert len(calls) == 2


@pytest.mark.unit
def test_force_clears_checkpoints_and_reruns(tmp_path, monkeypatch, capsys):
    """clear_checkpoints had no caller, so a stale checkpoint could only be removed by hand."""
    params, filelist, out = _project(tmp_path, n_files=1)
    cli = BFS2CLI()
    calls: list[dict] = []
    monkeypatch.setattr(cli, "_run_batch_pipeline", lambda **kw: (calls.append(kw), {"success": True})[1])

    cli.batch(str(params), str(filelist), stages="track", output_dir=str(out), gpu=False)
    assert len(calls) == 1

    cli.batch(str(params), str(filelist), stages="track", output_dir=str(out), gpu=False, force=True)
    assert len(calls) == 2
    assert "cleared 1 checkpoint" in capsys.readouterr().out


@pytest.mark.unit
def test_editing_one_stages_params_keeps_other_stages_checkpointed(tmp_path, monkeypatch):
    """The config hash is scoped per stage.

    Hashing the whole params dict made an edit to one stage's parameter re-run every
    other stage too, so tweaking a tracking value would discard finished segmentation
    on a resume.
    """
    params, filelist, out = _project(tmp_path, n_files=1)
    cli = BFS2CLI()
    calls: list[dict] = []
    monkeypatch.setattr(cli, "_run_batch_pipeline", lambda **kw: (calls.append(kw), {"success": True})[1])

    cli.batch(str(params), str(filelist), stages="segment,track", output_dir=str(out), gpu=False)
    assert _counts(calls) == {"segment": 1, "track": 1}

    text = params.read_text()
    assert "track_max_gap_dist,100.0" in text
    params.write_text(text.replace("track_max_gap_dist,100.0", "track_max_gap_dist,55.0"))

    calls.clear()
    cli.batch(str(params), str(filelist), stages="segment,track", output_dir=str(out), gpu=False)
    # Only track's parameter changed, so only track re-runs.
    assert _counts(calls) == {"track": 1}


@pytest.mark.unit
def test_shared_input_params_invalidate_every_stage(tmp_path, monkeypatch):
    """Params that identify the inputs are not stage-scoped."""
    params, filelist, out = _project(tmp_path, n_files=1)
    cli = BFS2CLI()
    calls: list[dict] = []
    monkeypatch.setattr(cli, "_run_batch_pipeline", lambda **kw: (calls.append(kw), {"success": True})[1])

    cli.batch(str(params), str(filelist), stages="segment,track", output_dir=str(out), gpu=False)
    calls.clear()

    text = params.read_text()
    assert "\nvoxel_xy_um," in text
    params.write_text(re.sub(r"\nvoxel_xy_um,[^,]*,", "\nvoxel_xy_um,0.999,", text, count=1))

    cli.batch(str(params), str(filelist), stages="segment,track", output_dir=str(out), gpu=False)
    assert _counts(calls) == {"segment": 1, "track": 1}
