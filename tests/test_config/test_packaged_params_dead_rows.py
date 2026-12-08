"""The packaged params CSV must not seed keys that nothing reads.

``bfs2/config/processing_parameters.csv`` contributes every row the registry does not
define to each direct-CLI params dict (``cli_parity._default_param_rows``), and from
there to ``--save-params-csv``. It still carried ``seg_method,3d_flows`` -- the
migrate-deleted duplicate of ``seg_nuclei_method`` -- so a run with
``seg_nuclei_method=2d_stitched`` wrote a contradictory ``seg_method=3d_flows`` row, plus
``classification_model`` (the classify stage reads ``cls_model_file``) and a dozen rows
no code reads at all.
"""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.unit

_PACKAGED_CSV = Path(__file__).resolve().parents[2] / "bfs2" / "config" / "processing_parameters.csv"

#: Rows removed from the packaged CSV: unregistered, and read by nothing in bfs2/.
_DEAD_ROWS = (
    "seg_method",
    "classification_model",
    "const_raw_max",
    "const_p99",
    "const_out_min",
    "const_out_max",
    "seg_nellie_label_level",
    "seg_workers",
    "seg_roi_skip_first",
    "seg_crop_tile_norm_smooth3d",
    "seg_multichannel_input",
    "seg_input_channel_handling",
    "seg_input_channel_axis",
    "seg_composite_channel_axis",
    "track_max_gap_dist",
    "track_max_gap_dist_um",
)


def _packaged_keys() -> set[str]:
    with _PACKAGED_CSV.open(encoding="utf-8", newline="") as handle:
        return {(row.get("Parameter") or "").strip() for row in csv.DictReader(handle)}


@pytest.mark.parametrize("key", _DEAD_ROWS)
def test_packaged_csv_drops_dead_row(key):
    assert key not in _packaged_keys()


@pytest.mark.parametrize("key", _DEAD_ROWS)
def test_direct_cli_seed_omits_dead_row(key):
    from bfs2.cli_parity import _default_params

    assert key not in _default_params()


def test_save_params_csv_writes_no_dead_rows_and_one_nuclei_method(tmp_path):
    """`--seg-nuclei-method 2d_stitched --save-params-csv` must not also write seg_method=3d_flows."""
    from bfs2.cli_entry import BFS2Console

    saved = tmp_path / "saved.csv"
    with patch.object(BFS2Console, "_run_batch_pipeline", return_value={"success": True}):
        exit_code = BFS2Console().preprocess(
            input_path=str(tmp_path / "in.nd2"),
            output_dir=str(tmp_path / "project"),
            gpu=False,
            save_params_csv=str(saved),
            seg_nuclei_method="2d_stitched",
        )

    assert exit_code == 0
    with saved.open(encoding="utf-8", newline="") as handle:
        rows = {row["Parameter"]: row["Value"] for row in csv.DictReader(handle)}
    assert rows["seg_nuclei_method"] == "2d_stitched"
    assert sorted(set(_DEAD_ROWS) & set(rows)) == []


def test_api_run_segmentation_passes_no_seg_method_to_the_orchestrator(tmp_path):
    """The API bridge sets seg_nuclei_method; the deleted duplicate must not ride along."""
    import bfs2.segmentation.orchestrator as orch
    from bfs2.api import run_segmentation
    from bfs2.types import SegmentationRequest

    scene = tmp_path / "preprocessed" / "img_S0"
    scene.mkdir(parents=True)
    nuclei_file = scene / "img_S0_C1_T0001.tif"
    nuclei_file.touch()
    request = SegmentationRequest(
        input_path=scene,
        output_dir=tmp_path / "segmented" / "img_S0",
        channel="C1",
        nuclei_method="2d_stitched",
        use_gpu=False,
        nuclei_input_override=nuclei_file,
        extra_params={"voxel_xy_um": "0.145", "voxel_z_um": "0.145"},
    )
    with patch.object(orch, "run_segmentation_pipeline", side_effect=RuntimeError("stop")) as pipeline:
        run_segmentation(request)

    pipeline.assert_called_once()
    params = pipeline.call_args.kwargs["params"]
    assert params["seg_nuclei_method"] == "2d_stitched"
    assert "seg_method" not in params
