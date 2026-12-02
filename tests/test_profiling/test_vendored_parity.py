"""BFS's vendored copy of ``deepcellmorpho.profiling`` behaves exactly like the fork's package.

The stage imports the fork when it is installed and the copy otherwise, so the two must give the
same numbers. Skipped where the fork (or the algorithm's own dependency) is not installed.
"""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pandas as pd
import pytest

from bfs2.profiling import pipeline as P
from bfs2.profiling.vendored import postprocess as v_post
from bfs2.profiling.vendored import retrieval as v_ret

from .conftest import make_plate_table

pytestmark = pytest.mark.unit

fork_ret = pytest.importorskip("deepcellmorpho.profiling.retrieval")
fork_post = pytest.importorskip("deepcellmorpho.profiling.postprocess")


@pytest.mark.parametrize(("vendored", "fork"), [(v_ret, fork_ret), (v_post, fork_post)])
def test_vendored_code_is_the_fork_code(vendored, fork):
    """Same syntax tree (docstrings included); only comments and ruff's formatting may differ."""
    ours = inspect.getsource(vendored)
    assert ours.startswith("# Vendored from DeepCellMorpho")
    assert ast.dump(ast.parse(ours)) == ast.dump(ast.parse(inspect.getsource(fork)))


def _well_table(n_emb: int = 6, n_compounds: int = 6) -> pd.DataFrame:
    """Well-level profiles in the fork's schema (``<i> RAW_VALUE`` features)."""
    table = make_plate_table(n_emb=n_emb, n_gpu=0, sites=1, objects=1, n_compounds=n_compounds)
    emb = [c for c in table.columns if c.startswith("emb_")]
    out = table.rename(columns={c: f"{i} RAW_VALUE" for i, c in enumerate(emb)})
    out = out.rename(
        columns={
            "Metadata_broad_sample": "broad_sample",
            "Metadata_paper_target": "target",
            "Metadata_Batch": "Metadata_batch_id",
            "Metadata_control_type": "control_type",
        }
    )
    # the fork's pickles carry object columns, not the plate join's "string" dtype
    return out.astype({"broad_sample": object, "target": object, "control_type": object, "Metadata_batch_id": object})


@pytest.mark.parametrize("engine", ["dense", "copairs"])
@pytest.mark.parametrize("task_name", ["PNSB", "PNSBW", "NSCB"])
def test_bfs_run_task_matches_the_fork_run_task(engine, task_name):
    pytest.importorskip("copairs")
    table = _well_table()
    table = table[table["control_type"].isna()].reset_index(drop=True)
    feats = v_ret.feature_columns(table)
    builders = {"PNSB": "pnsb_task", "PNSBW": "pnsbw_task", "NSCB": "nscb_task"}
    settings_kw = {"null_size": 2000, "engine": engine}

    fork = fork_ret.run_task(table, getattr(fork_ret, builders[task_name])(), fork_ret.RetrievalSettings(**settings_kw))
    ours = P.run_task(table, getattr(v_ret, builders[task_name])(), feats, v_ret.RetrievalSettings(**settings_kw))

    pd.testing.assert_frame_equal(ours.map, fork.map)
    pd.testing.assert_frame_equal(ours.ap, fork.ap)
    assert ours.mean_map == fork.mean_map and ours.accuracy == fork.accuracy


def test_postprocessing_matches_the_fork():
    pytest.importorskip("pycytominer")
    table = _well_table(n_emb=4)
    feats = v_ret.feature_columns(table)
    for name in ("spherize", "robust_mad"):
        np.testing.assert_array_equal(
            getattr(v_post, name)(table, features=feats)[feats].to_numpy(),
            getattr(fork_post, name)(table, features=feats)[feats].to_numpy(),
        )
    assert v_post.select_features(table, feats) == fork_post.select_features(table, feats)


def test_harmony_matches_the_fork():
    pytest.importorskip("harmonypy")
    # harmonypy clusters into round(n_wells / 30) groups and fails below two
    table = _well_table(n_emb=4, n_compounds=24)
    feats = v_ret.feature_columns(table)
    np.testing.assert_allclose(
        v_post.harmony(table, feats)[feats].to_numpy(), fork_post.harmony(table, feats)[feats].to_numpy()
    )
