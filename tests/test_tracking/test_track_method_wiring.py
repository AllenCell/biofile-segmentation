"""``track_method`` reaches the tracker, and its registered default is what actually runs.

The registry said ``hybrid`` while TrackingRequest had no field for it, so the CSV value
never left the params dict and every run (CTC and Fig 5 included) used the orchestrator's
own ``overlap``. ``overlap`` is also the only matcher there is: ``hungarian`` and
``hybrid`` are older names the tracker maps onto it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.adapters.params_adapter import params_to_tracking_request
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.types.requests import TRACKING_METHODS, TrackingRequest


def _registry(key: str) -> str:
    return next(row["Value"] for row in DEFAULT_PARAMS if row["Parameter"] == key)


@pytest.mark.unit
def test_registered_track_method_is_the_dataclass_default_and_a_valid_choice():
    assert _registry("track_method") == "overlap"
    assert TrackingRequest.__dataclass_fields__["tracking_method"].default == "overlap"
    assert set(TRACKING_METHODS) == {"overlap", "hungarian", "hybrid"}


@pytest.mark.unit
@pytest.mark.parametrize(("cell", "expected"), [(" Hybrid ", "hybrid"), ("hungarian", "hungarian"), ("", "overlap")])
def test_adapter_carries_the_csv_track_method(cell, expected, tmp_path):
    request = params_to_tracking_request({"track_method": cell}, tmp_path / "m", tmp_path / "o")
    assert request.tracking_method == expected


@pytest.mark.unit
def test_an_unknown_track_method_is_refused_by_name(tmp_path):
    with pytest.raises(ValueError, match="track_method='graph'"):
        params_to_tracking_request({"track_method": "graph"}, tmp_path / "m", tmp_path / "o")
    with pytest.raises(ValueError, match="track_method"):
        TrackingRequest(masks_dir=tmp_path, output_dir=tmp_path / "o", tracking_method="legacy")


def _two_frame_masks(root: Path) -> Path:
    masks_dir = root / "segmented" / "Raw_3d_flow"
    scene = masks_dir / "plate_S0"
    scene.mkdir(parents=True)
    for t in range(2):
        mask = np.zeros((4, 32, 32), dtype=np.uint16)
        mask[:, 8 + t : 16 + t, 8:16] = 1
        tifffile.imwrite(scene / f"plate_S0_C0_T{t:04d}_cp_masks.tif", mask, photometric="minisblack")
    return masks_dir


@pytest.mark.integration
@pytest.mark.parametrize("method", ["hybrid", "overlap"])
def test_run_tracking_hands_the_requested_method_to_the_tracker(method, tmp_path, monkeypatch):
    from bfs2.api import run_tracking
    from bfs2.tracking import orchestrator

    seen: list[str] = []

    class _Recording(orchestrator.NucleusTracker):
        def __init__(self, *args, **kwargs):
            seen.append(kwargs["matcher"])
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(orchestrator, "NucleusTracker", _Recording)
    request = TrackingRequest(
        masks_dir=_two_frame_masks(tmp_path),
        output_dir=tmp_path / "tracked",
        tracking_method=method,
        search_radius=20.0,
        voxel_xy_um=1.0,
        voxel_z_um=1.0,
        use_gpu=False,
        num_workers=1,
        link_model="none",
    )
    result = run_tracking(request)
    assert result.success, result.error_message
    assert seen and set(seen) == {method}
