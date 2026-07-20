"""Unit tests for the null-model Simularium export."""

from __future__ import annotations

import json

import numpy as np
import pytest

from bfs2.plugins._null_model_simularium import simulariumio_available, trajectory_to_simularium


@pytest.mark.unit
def test_simulariumio_available_returns_bool():
    assert isinstance(simulariumio_available(), bool)


@pytest.mark.unit
def test_trajectory_to_simularium_rejects_bad_shape(tmp_path):
    pytest.importorskip("simulariumio")
    bad = np.zeros((3, 4))  # not (T, N, 3)
    with pytest.raises(ValueError, match=r"\(T, N, 3\)"):
        trajectory_to_simularium(
            bad,
            np.ones(4),
            tmp_path / "x.simularium",
            box_size_um=100.0,
            time_step_min=1.0,
        )


@pytest.mark.unit
def test_trajectory_to_simularium_writes_valid_file(tmp_path):
    simulariumio = pytest.importorskip("simulariumio")
    del simulariumio  # only needed to skip when absent
    n_t, n_n = 3, 4
    traj = np.zeros((n_t, n_n, 3), dtype=float)
    # give a recognizable z coordinate so we can check the (z,y,x)->(x,y,z) swap
    traj[:, :, 0] = 7.0  # z
    radii = np.full(n_n, 2.5)
    out = trajectory_to_simularium(
        traj,
        radii,
        tmp_path / "null_model.simularium",
        box_size_um=(50.0, 50.0, 50.0),
        time_step_min=1.0,
    )
    assert out.exists()
    payload = json.loads(out.read_text())
    assert payload["trajectoryInfo"]["totalSteps"] == n_t
    # z=7 must land in the world-z slot (index 2) after the axis reorder
    first_agent = payload["spatialData"]["bundleData"][0]["data"]
    # Simularium agent record: [vizType, uid, typeId, x, y, z, rx, ry, rz, radius, nSub]
    assert first_agent[5] == pytest.approx(7.0)
