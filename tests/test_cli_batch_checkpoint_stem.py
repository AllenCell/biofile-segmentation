"""Checkpoint keys for `bfs batch` must be unique per scene, not per file.

`_scene_file_stem` deliberately drops the `_S{n}` suffix because it names the *prefix*
of a scene folder. Real file lists carry one row per scene sharing a single `path`
(plus `scene_index`), so keying checkpoints on the bare stem made every scene of a
multi-scene ND2 collide: row 0 wrote `.checkpoints/<stage>/<stem>.done` and rows 1..N
were then skipped for every stage, so only one position was ever processed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.cli import BFS2CLI, _batch_checkpoint_stem
from bfs2.config.params_io import ensure_default_params
from bfs2.utils.checkpoint import write_checkpoint


def _params_csv(tmp_path: Path) -> Path:
    path = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(path)
    return path


def _multi_scene_filelist(tmp_path: Path, n_scenes: int = 3) -> Path:
    """One physical file, one row per scene — the shape that used to collide."""
    raw = tmp_path / "plate.nd2"
    raw.write_bytes(b"")
    df = pd.DataFrame(
        {
            "path": [str(raw)] * n_scenes,
            "scene_index": list(range(n_scenes)),
            "selected": [True] * n_scenes,
        }
    )
    path = tmp_path / "file_list.csv"
    df.to_csv(path, index=False)
    return path


def _run_batch(tmp_path: Path, filelist: Path, monkeypatch, stages: str = "segment"):
    """Drive `batch()` with the per-file worker stubbed, returning the stems it saw."""
    cli = BFS2CLI()
    seen: list[str] = []

    def fake_run_batch_pipeline(**kwargs):
        seen.append(kwargs["input_path"])
        return {"success": True}

    monkeypatch.setattr(cli, "_run_batch_pipeline", fake_run_batch_pipeline)
    exit_code = cli.batch(
        str(_params_csv(tmp_path)),
        str(filelist),
        stages=stages,
        output_dir=str(tmp_path / "project"),
        gpu=False,
    )
    return exit_code, seen


@pytest.mark.unit
def test_checkpoint_stem_includes_scene_when_the_row_has_one():
    assert _batch_checkpoint_stem("plate", "0") == "plate_S0"
    assert _batch_checkpoint_stem("plate", "7") == "plate_S7"


@pytest.mark.unit
def test_checkpoint_stem_falls_back_to_file_stem_without_a_scene():
    assert _batch_checkpoint_stem("plate", None) == "plate"
    assert _batch_checkpoint_stem("plate", "") == "plate"
    assert _batch_checkpoint_stem("plate", "  ") == "plate"


@pytest.mark.unit
def test_multi_scene_rows_each_get_their_own_checkpoint(tmp_path, monkeypatch):
    filelist = _multi_scene_filelist(tmp_path, n_scenes=3)
    exit_code, seen = _run_batch(tmp_path, filelist, monkeypatch)

    assert exit_code == 0
    assert len(seen) == 3, "every scene row must reach the pipeline"
    markers = sorted(p.name for p in (tmp_path / "project" / ".checkpoints" / "segment").glob("*.done"))
    assert markers == ["plate_S0.done", "plate_S1.done", "plate_S2.done"]


@pytest.mark.unit
def test_sibling_scene_checkpoint_does_not_skip_the_other_scenes(tmp_path, monkeypatch):
    """The regression: row 0's marker used to suppress rows 1..N for every stage."""
    filelist = _multi_scene_filelist(tmp_path, n_scenes=3)
    project = tmp_path / "project"
    write_checkpoint(project, "segment", "plate_S0")

    exit_code, seen = _run_batch(tmp_path, filelist, monkeypatch)

    assert exit_code == 0
    assert len(seen) == 2, "only the checkpointed scene may be skipped"


@pytest.mark.unit
def test_checkpoint_stem_matches_the_scene_folder_convention():
    """The key must equal the on-disk scene folder name so a marker is traceable to
    the directory it covers (`{scene_stem(path)}_S{n}`)."""
    from bfs2.utils.path_utils import scene_stem

    path = "/data/plate.nd2"
    assert _batch_checkpoint_stem(scene_stem(path), "4") == f"{scene_stem(path)}_S4"


@pytest.mark.unit
def test_single_scene_per_file_rows_do_not_collide(tmp_path, monkeypatch):
    """Distinct files with no scene column keep one marker each (unchanged behavior)."""
    files = []
    for i in range(3):
        raw = tmp_path / f"pos{i}.nd2"
        raw.write_bytes(b"")
        files.append(str(raw))
    path = tmp_path / "file_list.csv"
    pd.DataFrame({"path": files, "selected": [True] * 3}).to_csv(path, index=False)

    exit_code, seen = _run_batch(tmp_path, path, monkeypatch)

    assert exit_code == 0
    assert len(seen) == 3
    markers = sorted(p.name for p in (tmp_path / "project" / ".checkpoints" / "segment").glob("*.done"))
    assert markers == ["pos0.done", "pos1.done", "pos2.done"]
