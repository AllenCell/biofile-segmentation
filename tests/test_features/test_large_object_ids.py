"""Object ids at or above 2**31 must survive feature extraction unchanged.

Two int32 casts wrapped them to negative values: the CP relabel cast the mask to int32
(the CPU relabel then raised on the negative ids, the GPU relabel treated them as
background), and the compartment / structure / CP merges cast object_id to int32 (pandas
wraps silently), so the ids in the table were wrong and could not be matched.
"""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
tifffile = pytest.importorskip("tifffile")
pytest.importorskip("cp_measure")

BIG = 2**31 + 1000


def _project(root, offset):
    from scipy import ndimage

    scene = "exp_S00"
    for d in ("segmentation/nuclei", "segmentation/cell", "raw"):
        (root / d / scene).mkdir(parents=True)
    rng = np.random.default_rng(3)
    for t in range(2):
        nuc = np.zeros((4, 24, 24), dtype=np.uint32)
        nuc[1:3, 2:7, 2:7] = offset + 1
        nuc[1:3, 12:18, 10:16] = offset + 2
        nuc[0:2, 18:23, 2:6] = offset + 3 + t
        cell = ndimage.grey_dilation(nuc, size=(1, 3, 3))
        tifffile.imwrite(root / "segmentation/nuclei" / scene / f"{scene}_T{t:04d}_cp_masks.tif", nuc)
        tifffile.imwrite(root / "segmentation/cell" / scene / f"{scene}_T{t:04d}_cp_masks.tif", cell)
        tifffile.imwrite(
            root / "raw" / scene / f"{scene}_C0_T{t:04d}.tif", rng.integers(100, 4000, nuc.shape).astype(np.uint16)
        )
    return root / "segmentation" / "nuclei", root / "raw", root / "features"


def _run(root, offset):
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    masks_dir, raw_dir, out_dir = _project(root, offset)
    params = {
        "compartments": ["segmentation/nuclei", "segmentation/cell"],
        "feat_mask_pattern_segmentation/nuclei": "*_cp_masks*.tif",
        "feat_mask_pattern_segmentation/cell": "*_cp_masks*.tif",
        "basic_metrics": "voxels,int_mean",
        "position_metrics": "centroid",
        "cp_enabled": True,
        "cp_use_gpu": False,
        "cp_enable_intensity": True,
        "cp_timing_logs": False,
        "feat_io_workers": 1,
        "feat_compute_workers": 1,
    }
    result = run_feature_extraction_pipeline(masks_dir, raw_dir, out_dir, channels=["C0"], use_gpu=False, params=params)
    return pd.read_csv(result["output_path"])


@pytest.mark.integration
def test_ids_at_or_above_2_31_give_the_same_table_as_small_ids(tmp_path):
    """Test that shifting every id by 2**31 + 1000 shifts object_id and changes nothing else."""
    small = _run(tmp_path / "small", 0)
    big = _run(tmp_path / "big", BIG)

    assert big["object_id"].min() > 2**31, "object ids were wrapped"
    assert big["object_id"].tolist() == (small["object_id"] + BIG).tolist()
    assert list(big.columns) == list(small.columns)
    cp_cols = [c for c in small.columns if c.startswith("cp_Intensity")]
    assert cp_cols and not big[cp_cols].isna().any().any(), "CP columns lost for large ids"
    other = [c for c in small.columns if c != "object_id"]
    pd.testing.assert_frame_equal(big[other], small[other])


@pytest.mark.unit
def test_cpu_relabel_keeps_ids_at_or_above_2_31():
    """Test that the CPU relabel no longer sees wrapped (negative) ids and keeps the originals."""
    from bfs2.features.cp_measure_wrapper import prepare_cp_mask

    mask = np.array([[[0, BIG + 5, 7], [BIG + 5, 0, 2**32 - 1]]], dtype=np.uint32)
    prep = prepare_cp_mask(mask, use_gpu=False)
    assert prep.relabeled.dtype == np.int32
    assert prep.relabeled.tolist() == [[[0, 2, 1], [2, 0, 3]]]
    assert prep.inverse_map.dtype == np.int64
    assert prep.inverse_map.tolist() == [0, 7, BIG + 5, 2**32 - 1]
