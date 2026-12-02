"""Label-free training with temporal context: pairing neighbouring frames, checkpoint and recipe."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.training.labelfree_arch import plan_input_inflation
from bfs2.training.labelfree_project import discover_project_pairs
from bfs2.training.labelfree_recipe import build_train_labelfree_command
from bfs2.training.labelfree_trainer import (
    LFSourcePair,
    attach_temporal_context,
    build_checkpoint_payload,
    load_lf_input,
    prepare_lf_staging,
)
from bfs2.types.requests import LabelFreeTrainingRequest


def _make_timelapse_project(root: Path, bf_timepoints, target_timepoints, stem="exp") -> Path:
    """A BFS project with one scene: brightfield C3 frames and nuclei C1 targets at the given timepoints."""
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\n"
        "nuclei_channel_index,1,io,Nuclei channel\n"
        "cyto_channel_index,0,io,Cyto channel\n"
        "bf_channel_index,3,io,Brightfield channel\n"
        "channel_count,4,io,Channels\n"
    )
    raw = root / "preprocessed" / "Raw_Crop" / f"{stem}_S1"
    deep = root / "preprocessed" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop" / f"{stem}_S1"
    raw.mkdir(parents=True)
    deep.mkdir(parents=True)
    for t in bf_timepoints:
        tifffile.imwrite(str(raw / f"{stem}_S1_C3_T{t:04d}.tif"), np.full((4, 8, 8), 100 * t, np.uint16))
    for t in target_timepoints:
        tifffile.imwrite(str(raw / f"{stem}_S1_C1_T{t:04d}.tif"), np.ones((4, 8, 8), np.uint16))
        tifffile.imwrite(str(deep / f"{stem}_S1_C1_T{t:04d}.tif"), np.ones((4, 8, 8), np.uint16) * 2)
    return root


def _names(pair: LFSourcePair) -> list[str]:
    return [p.name for p in pair.context_paths]


@pytest.mark.unit
def test_attach_temporal_context_takes_neighbours_from_every_brightfield_frame(tmp_path):
    """T2 and T3 have targets; their context reaches T1 and T4, which have none."""
    proj = _make_timelapse_project(tmp_path / "proj", bf_timepoints=[1, 2, 3, 4], target_timepoints=[2, 3])
    pairs = attach_temporal_context(discover_project_pairs(proj, "nuclei", "preprocessed"), 1)

    by_stem = {p.stem: p for p in pairs}
    assert _names(by_stem["exp_S1_T0002"]) == ["exp_S1_C3_T0001.tif", "exp_S1_C3_T0002.tif", "exp_S1_C3_T0003.tif"]
    assert _names(by_stem["exp_S1_T0003"]) == ["exp_S1_C3_T0002.tif", "exp_S1_C3_T0003.tif", "exp_S1_C3_T0004.tif"]
    assert all(p.input_path == p.context_paths[1] for p in pairs)


@pytest.mark.unit
def test_attach_temporal_context_repeats_the_edge_frame(tmp_path):
    proj = _make_timelapse_project(tmp_path / "proj", bf_timepoints=[1, 2, 3], target_timepoints=[1, 3])
    pairs = {p.stem: p for p in attach_temporal_context(discover_project_pairs(proj, "nuclei", "preprocessed"), 1)}
    assert _names(pairs["exp_S1_T0001"]) == ["exp_S1_C3_T0001.tif", "exp_S1_C3_T0001.tif", "exp_S1_C3_T0002.tif"]
    assert _names(pairs["exp_S1_T0003"]) == ["exp_S1_C3_T0002.tif", "exp_S1_C3_T0003.tif", "exp_S1_C3_T0003.tif"]


@pytest.mark.unit
def test_attach_temporal_context_refuses_a_stem_without_its_neighbours(tmp_path):
    """A subsampled series (every other frame) has no t-1/t+1: refused, never silently t-2/t+2."""
    proj = _make_timelapse_project(tmp_path / "proj", bf_timepoints=[1, 3, 5], target_timepoints=[3])
    pairs = discover_project_pairs(proj, "nuclei", "preprocessed")
    with pytest.raises(ValueError, match=r"exp_S1_C3_T0003\.tif needs T2, T4") as err:
        attach_temporal_context(pairs, 1)
    assert "--include-stems" in str(err.value) and "--temporal-context 0" in str(err.value)


@pytest.mark.unit
def test_attach_temporal_context_refuses_a_suffix_mode_stem_without_a_timepoint(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    for name in ("scene0_input.tif", "scene0_target.tif"):
        tifffile.imwrite(str(d / name), np.ones((4, 8, 8), np.uint16))
    pair = LFSourcePair(stem="scene0", input_path=d / "scene0_input.tif", target_path=d / "scene0_target.tif")
    with pytest.raises(ValueError, match="has no _T<timepoint>"):
        attach_temporal_context([pair], 1)


@pytest.mark.unit
def test_attach_temporal_context_refuses_a_neighbour_of_another_shape_before_training(tmp_path):
    proj = _make_timelapse_project(tmp_path / "proj", bf_timepoints=[1, 2, 3], target_timepoints=[2])
    tifffile.imwrite(
        str(proj / "preprocessed" / "Raw_Crop" / "exp_S1" / "exp_S1_C3_T0003.tif"), np.ones((5, 8, 8), np.uint16)
    )
    with pytest.raises(ValueError, match=r"exp_S1_C3_T0003\.tif is \(5, 8, 8\)"):
        attach_temporal_context(discover_project_pairs(proj, "nuclei", "preprocessed"), 1)


@pytest.mark.unit
def test_attach_temporal_context_zero_leaves_the_pairs_alone(tmp_path):
    proj = _make_timelapse_project(tmp_path / "proj", bf_timepoints=[1, 3], target_timepoints=[3])
    pairs = discover_project_pairs(proj, "nuclei", "preprocessed")
    assert attach_temporal_context(pairs, 0) is pairs
    assert pairs[0].context_paths == ()


@pytest.mark.unit
def test_prepare_lf_staging_attaches_context_and_records_it(tmp_path):
    proj = _make_timelapse_project(tmp_path / "proj", bf_timepoints=[1, 2, 3, 4], target_timepoints=[2, 3])
    request = LabelFreeTrainingRequest(
        project_dirs=[proj], from_scratch=True, output_dir=tmp_path / "out", temporal_context=1, cnr_gate=False
    )

    staging = prepare_lf_staging(request, tmp_path / "out")

    assert all(len(p.context_paths) == 3 for p in staging.train_pairs + staging.test_pairs)
    with staging.training_set_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and all(len(r["context_paths"].split(";")) == 3 for r in rows)


@pytest.mark.unit
def test_prepare_lf_staging_without_context_writes_the_same_csv_as_before(tmp_path):
    proj = _make_timelapse_project(tmp_path / "proj", bf_timepoints=[1, 3], target_timepoints=[1, 3])
    request = LabelFreeTrainingRequest(
        project_dirs=[proj], from_scratch=True, output_dir=tmp_path / "out", cnr_gate=False
    )

    staging = prepare_lf_staging(request, tmp_path / "out")

    header = staging.training_set_csv.read_text(encoding="utf-8").splitlines()[0]
    assert header == "split,dataset_dir,stem,input_path,target_path"


@pytest.mark.unit
def test_load_lf_input_zscores_each_frame_on_its_own(tmp_path):
    proj = _make_timelapse_project(tmp_path / "proj", bf_timepoints=[1, 2, 3], target_timepoints=[2])
    for t, scale in ((1, 1.0), (2, 5.0), (3, 30.0)):  # different brightness per frame
        path = proj / "preprocessed" / "Raw_Crop" / "exp_S1" / f"exp_S1_C3_T{t:04d}.tif"
        tifffile.imwrite(str(path), (np.arange(256, dtype=np.float32).reshape(4, 8, 8) * scale).astype(np.uint16))
    (pair,) = attach_temporal_context(discover_project_pairs(proj, "nuclei", "preprocessed"), 1)

    x = load_lf_input(pair)

    assert x.shape == (3, 4, 8, 8)
    np.testing.assert_allclose(x.reshape(3, -1).mean(axis=1), 0.0, atol=1e-5)
    np.testing.assert_allclose(x.reshape(3, -1).std(axis=1), 1.0, atol=1e-4)
    assert load_lf_input(LFSourcePair("s", pair.input_path, pair.target_path)).shape == (4, 8, 8)


# ---------------------------------------------------------------------------
# Request, checkpoint, recipe and CLI
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("value", [-1, 1.5, True, "1", float("nan")])
def test_request_refuses_an_invalid_temporal_context(tmp_path, value):
    with pytest.raises(ValueError, match="temporal_context"):
        LabelFreeTrainingRequest(
            dataset_dirs=[tmp_path], from_scratch=True, output_dir=tmp_path / "out", temporal_context=value
        )


@pytest.mark.unit
def test_checkpoint_records_the_temporal_context_and_leaves_single_frame_checkpoints_unchanged():
    kwargs = {"roi": (8, 16, 16), "overlap": 0.25, "sw_batch_size": 4, "mode": "gaussian"}
    assert build_checkpoint_payload({}, {}, temporal_context=1, **kwargs)["hyper_parameters"]["temporal_context"] == 1
    assert "temporal_context" not in build_checkpoint_payload({}, {}, **kwargs)["hyper_parameters"]


@pytest.mark.unit
def test_inference_config_records_the_temporal_context(tmp_path):
    pytest.importorskip("omegaconf")
    from omegaconf import OmegaConf

    from bfs2.training.labelfree_arch import emit_inference_config

    kwargs = {"roi_size": (8, 16, 16), "overlap": 0.25, "sw_batch_size": 4}
    one = OmegaConf.load(str(emit_inference_config({"in_channels": 1}, tmp_path / "a.yaml", **kwargs)))
    three = OmegaConf.load(
        str(emit_inference_config({"in_channels": 3}, tmp_path / "b.yaml", temporal_context=1, **kwargs))
    )
    assert "temporal_context" not in one.model
    assert three.model.temporal_context == 1


@pytest.mark.unit
def test_recipe_replays_the_temporal_context(tmp_path):
    base = {"project_dirs": [tmp_path / "p"], "base_ckpt": tmp_path / "pad_mit50.ckpt", "output_dir": tmp_path / "o"}
    assert "--temporal-context 1" in build_train_labelfree_command(LabelFreeTrainingRequest(**base, temporal_context=1))
    assert "--temporal-context" not in build_train_labelfree_command(LabelFreeTrainingRequest(**base))


@pytest.mark.unit
def test_cli_train_labelfree_passes_the_temporal_context(tmp_path, monkeypatch):
    import bfs2.cli as cli

    seen: list[LabelFreeTrainingRequest] = []

    class _Result:
        success = True

    monkeypatch.setattr(cli, "run_labelfree_training", lambda request, **_k: seen.append(request) or _Result())
    monkeypatch.setattr(cli, "_print_result", lambda *a, **k: None)

    rc = cli.BFS2CLI().train_labelfree(
        dataset_dirs=str(tmp_path), init="scratch", output_dir=str(tmp_path / "out"), temporal_context=1
    )

    assert rc == 0
    assert seen[0].temporal_context == 1


@pytest.mark.unit
def test_plan_input_inflation_refuses_weights_that_differ_in_another_way():
    have = {"input_block.conv1.conv.weight": (32, 1, 3, 3, 3), "out.weight": (1, 32, 1, 1, 1)}
    want = {"input_block.conv1.conv.weight": (32, 3, 3, 3, 3), "out.weight": (1, 32, 1, 1, 1)}
    assert plan_input_inflation(have, want, 3) == ["input_block.conv1.conv.weight"]
    with pytest.raises(ValueError, match="out.weight has shape"):
        plan_input_inflation(have, {**want, "out.weight": (2, 32, 1, 1, 1)}, 3)
    with pytest.raises(ValueError, match="none of its weights reads a single input channel"):
        plan_input_inflation(want, want, 3)
