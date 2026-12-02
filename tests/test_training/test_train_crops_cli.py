"""The make/review/stage_train_crops commands, driven through the `bfs` console surface Fire routes."""

from __future__ import annotations

import fire
import numpy as np
import pandas as pd
import pytest
import tifffile


def _console():
    from bfs2.cli_entry import BFS2Console

    return BFS2Console()


def _series(root):
    img_dir, mask_dir = root / "img", root / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()
    for t in range(3):
        lab = np.zeros((4, 24, 24), np.uint16)
        lab[1:3, 4:12, 4:12] = 1
        lab[1:3, 12:20, 12:20] = 2
        tifffile.imwrite(img_dir / f"s_T{t:04d}.tif", (lab * 400 + 50).astype(np.uint16))
        tifffile.imwrite(mask_dir / f"s_T{t:04d}.tif", lab)
    return img_dir, mask_dir


@pytest.mark.unit
def test_train_crops_commands_make_review_stage_through_console(tmp_path, monkeypatch, capsys):
    img_dir, mask_dir = _series(tmp_path)
    cands = tmp_path / "cands"
    argv = ["make_train_crops", str(img_dir), str(mask_dir), str(cands), "--t_first=1", "--voxel_z_um=1.0"]
    assert fire.Fire(_console(), command=[*argv, "--voxel_xy_um=0.25"]) == 0
    df = pd.read_csv(cands / "candidates.csv")
    assert df.t.min() >= 1 and "bfs review_train_crops" in capsys.readouterr().out

    launched = {}
    monkeypatch.setattr(
        "bfs2.visualization.training_crop_review.launch_crop_review",
        lambda folder, voxel_size: launched.update(folder=folder, voxel=voxel_size),
    )
    assert fire.Fire(_console(), command=["review_train_crops", str(cands)]) == 0
    assert launched["voxel"] == (1.0, 0.25, 0.25) and launched["folder"] == cands.resolve()

    pd.DataFrame({"stem": list(df.stem), "verdict": ["accept"] * len(df), "comment": ""}).to_csv(
        cands / "review.csv", index=False
    )
    train = tmp_path / "train"
    assert fire.Fire(_console(), command=["stage_train_crops", str(cands), str(train)]) == 0
    out = capsys.readouterr().out
    assert "--anisotropy 4 --min-objects-per-slice 1" in out
    assert (train / "manifest.csv").exists()


@pytest.mark.unit
def test_review_train_crops_without_candidates_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="make_train_crops"):
        _console().review_train_crops(str(tmp_path))


@pytest.mark.unit
def test_review_train_crops_explicit_voxel_overrides_recorded(tmp_path, monkeypatch):
    pd.DataFrame({"stem": ["a"], "voxel_z_um": [2.0], "voxel_xy_um": [0.26]}).to_csv(
        tmp_path / "candidates.csv", index=False
    )
    seen = {}
    monkeypatch.setattr(
        "bfs2.visualization.training_crop_review.launch_crop_review",
        lambda folder, voxel_size: seen.update(voxel=voxel_size),
    )
    _console().review_train_crops(str(tmp_path), voxel_z_um=0.5, voxel_xy_um=0.1)
    assert seen["voxel"] == (0.5, 0.1, 0.1)
