"""`bfs batch --stages` must reject typos instead of silently running nothing.

`_run_batch_pipeline` is a chain of `if "<stage>" in stages:` blocks with no else, so
an unrecognized stage executed nothing, returned the success dict, and still wrote a
`.done` checkpoint — indistinguishable from a stage that ran.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.cli import BFS2CLI
from bfs2.config.params_io import ensure_default_params
from bfs2.config.stages import PIPELINE_STAGES


def _project(tmp_path: Path) -> tuple[Path, Path, Path]:
    params = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(params)
    raw = tmp_path / "pos0.nd2"
    raw.write_bytes(b"")
    filelist = tmp_path / "file_list.csv"
    pd.DataFrame({"path": [str(raw)], "selected": [True]}).to_csv(filelist, index=False)
    return params, filelist, tmp_path / "project"


def _run(tmp_path: Path, stages: str, monkeypatch) -> tuple[int, int, Path]:
    params, filelist, out = _project(tmp_path)
    cli = BFS2CLI()
    calls = {"n": 0}

    def fake_run_batch_pipeline(**kwargs):
        calls["n"] += 1
        return {"success": True}

    monkeypatch.setattr(cli, "_run_batch_pipeline", fake_run_batch_pipeline)
    code = cli.batch(str(params), str(filelist), stages=stages, output_dir=str(out), gpu=False)
    return code, calls["n"], out


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["featurez", "postprocessing", "feature", "Segment"])
def test_unknown_stage_returns_exit_code_1(tmp_path, monkeypatch, bad):
    code, n_calls, _ = _run(tmp_path, bad, monkeypatch)
    assert code == 1
    assert n_calls == 0, "nothing may run once a stage name is rejected"


@pytest.mark.unit
def test_unknown_stage_writes_no_checkpoint(tmp_path, monkeypatch):
    _, _, out = _run(tmp_path, "featurez", monkeypatch)
    assert not (out / ".checkpoints").exists()


@pytest.mark.unit
def test_unknown_stage_is_rejected_even_alongside_valid_ones(tmp_path, monkeypatch):
    code, n_calls, _ = _run(tmp_path, "segment,featurez", monkeypatch)
    assert code == 1
    assert n_calls == 0


@pytest.mark.unit
def test_empty_stage_list_returns_exit_code_1(tmp_path, monkeypatch):
    code, n_calls, _ = _run(tmp_path, " , ", monkeypatch)
    assert code == 1
    assert n_calls == 0


@pytest.mark.unit
def test_every_canonical_stage_is_accepted(tmp_path, monkeypatch):
    code, n_calls, _ = _run(tmp_path, ",".join(PIPELINE_STAGES), monkeypatch)
    assert code == 0
    assert n_calls == len(PIPELINE_STAGES)
