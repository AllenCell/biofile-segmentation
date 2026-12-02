"""Colocalization runs in the feature pipeline for the first two selected channels.

The cp_enable_pearson/manders/costes/rwc flags used to produce no columns at all:
both CP call sites passed ``second_image=None``, so the colocalization block never
ran and nothing said so.
"""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
tifffile = pytest.importorskip("tifffile")
pytest.importorskip("cp_measure")

from cp_measure.core import measurecolocalization as cpm  # noqa: E402

COLOC_FLAGS = ("cp_enable_pearson", "cp_enable_manders", "cp_enable_costes", "cp_enable_rwc", "cp_enable_coloc_overlap")


def _write_project(root, c1_timepoints=(0, 1)):
    masks_dir = root / "segmentation" / "nuclei"
    raw_dir = root / "preprocessed"
    scene = "exp_S00"
    (masks_dir / scene).mkdir(parents=True)
    (raw_dir / scene).mkdir(parents=True)
    rng = np.random.default_rng(3)
    images = {}
    lab = np.zeros((4, 16, 16), dtype=np.uint16)
    lab[1:3, 2:6, 2:6] = 5
    lab[0:4, 9:14, 8:13] = 9
    lab[1:4, 1:5, 10:15] = 12
    for t in range(2):
        tifffile.imwrite(masks_dir / scene / f"{scene}_T{t:04d}_cp_masks.tif", lab)
        c0 = rng.integers(100, 4000, lab.shape).astype(np.uint16)
        c1 = (c0 // 2 + rng.integers(0, 2000, lab.shape)).astype(np.uint16)
        tifffile.imwrite(raw_dir / scene / f"{scene}_C0_T{t:04d}.tif", c0)
        if t in c1_timepoints:
            tifffile.imwrite(raw_dir / scene / f"{scene}_C1_T{t:04d}.tif", c1)
        images[t] = (c0, c1)
    return masks_dir, raw_dir, root / "features", lab, images


def _params(**flags):
    params = {
        "compartments": ["segmentation/nuclei"],
        "feat_mask_pattern_segmentation/nuclei": "*_cp_masks*.tif",
        "basic_metrics": "voxels,int_mean",
        "position_metrics": "centroid",
        "cp_enabled": True,
        "cp_use_gpu": False,
        "cp_timing_logs": False,
        "feat_io_workers": 1,
        "feat_compute_workers": 1,
    }
    params.update(flags)
    return params


def _expected(lab, c0, c1, monkeypatch):
    """cp_measure on the 0-1 images BFS hands it, Costes at the 16-bit source scale."""
    labels = np.unique(lab[lab > 0])
    masks = ((np.searchsorted(labels, lab) + 1) * (lab > 0)).astype(np.int32)
    p1 = c0.astype(np.float32) / 65535
    p2 = c1.astype(np.float32) / 65535
    out = {}
    out.update(cpm.get_correlation_pearson(p1, p2, masks))
    out.update(cpm.get_correlation_manders_fold(p1, p2, masks, thr=15))
    out.update(cpm.get_correlation_rwc(p1, p2, masks, thr=15))
    out.update(cpm.get_correlation_overlap(p1, p2, masks, thr=15))
    with monkeypatch.context() as m:
        m.setattr(cpm, "infer_scale", lambda _data: 65535)
        out.update(cpm.get_correlation_costes(p1, p2, masks))
    return labels, out


@pytest.mark.integration
def test_colocalization_flags_write_pair_columns_equal_to_cp_measure(tmp_path, monkeypatch, capsys):
    """Test that the coloc flags add C0xC1 columns whose values are cp_measure's on the same images."""
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    masks_dir, raw_dir, out_dir, lab, images = _write_project(tmp_path)
    params = _params(**dict.fromkeys(COLOC_FLAGS, True))
    run_feature_extraction_pipeline(masks_dir, raw_dir, out_dir, channels=["C0", "C1"], use_gpu=False, params=params)

    assert "Colocalization pair per compartment: C0 x C1" in capsys.readouterr().err
    df = pd.read_csv(out_dir / "features.csv")
    coloc_cols = sorted(c for c in df.columns if "Correlation" in c)
    assert coloc_cols == sorted(
        f"cp_Correlation_{name}_C0xC1_nuclei"
        for name in (
            "Pearson",
            "Slope",
            "Manders_1",
            "Manders_2",
            "RWC_1",
            "RWC_2",
            "Overlap",
            "K_1",
            "K_2",
            "Costes_1",
            "Costes_2",
        )
    )
    for t, (c0, c1) in images.items():
        labels, expected = _expected(lab, c0, c1, monkeypatch)
        rows = df[df["timepoint"] == t].set_index("object_id").loc[labels]
        for name, values in expected.items():
            # Costes is cp_measure's own code: only the pipeline's CSV round trips
            # move it. The others differ by cp_measure's float32 sums.
            tol = {"rtol": 1e-12} if "Costes" in name else {"rtol": 1e-5, "atol": 1e-7}
            np.testing.assert_allclose(
                rows[f"cp_{name}_C0xC1_nuclei"].to_numpy(), values, err_msg=f"t={t} {name}", **tol
            )


@pytest.mark.integration
def test_colocalization_with_one_channel_warns_and_writes_no_columns(tmp_path, capsys):
    """Test that a coloc flag with a single selected channel says why no Correlation columns appear."""
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    masks_dir, raw_dir, out_dir, _lab, _images = _write_project(tmp_path)
    params = _params(cp_enable_pearson=True, cp_enable_intensity=True)
    run_feature_extraction_pipeline(masks_dir, raw_dir, out_dir, channels=["C0"], use_gpu=False, params=params)

    assert "Colocalization needs two channels but only [0] is selected" in capsys.readouterr().err
    df = pd.read_csv(out_dir / "features.csv")
    assert not [c for c in df.columns if "Correlation" in c]
    assert any(c.startswith("cp_Intensity_") for c in df.columns)


@pytest.mark.integration
def test_colocalization_skips_a_timepoint_without_the_second_channel(tmp_path, capsys):
    """Test that a timepoint missing the second channel's image is named and left without values."""
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    masks_dir, raw_dir, out_dir, _lab, _images = _write_project(tmp_path, c1_timepoints=(0,))
    params = _params(cp_enable_pearson=True)
    run_feature_extraction_pipeline(masks_dir, raw_dir, out_dir, channels=["C0", "C1"], use_gpu=False, params=params)

    assert "colocalization: no image for C1 at t=1" in capsys.readouterr().err
    df = pd.read_csv(out_dir / "features.csv")
    pearson = df.set_index("timepoint")["cp_Correlation_Pearson_C0xC1_nuclei"]
    assert pearson.loc[0].notna().all() and pearson.loc[1].isna().all()


@pytest.mark.unit
def test_pair_suffix_names_only_the_colocalization_columns():
    """Test that texture's one-channel Haralick Correlation keeps its channel suffix while coloc columns name the pair."""
    from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

    results = {
        "__inverse_label_map__": np.array([0, 5, 9]),
        "Correlation_Pearson": [0.1, 0.2],
        "Correlation_K_2": [0.5, 0.6],
        "Correlation_3_00_64": np.array([0.3, 0.4]),
    }
    df = convert_cp_results_to_dataframe(results, np.zeros((2, 2)), channel=0, mask_type="nuclei", coloc_channel=1)

    assert {"cp_Correlation_Pearson_C0xC1_nuclei", "cp_Correlation_K_2_C0xC1_nuclei"} <= set(df.columns)
    assert "cp_Correlation_3_00_64_C0_nuclei" in df.columns
    assert df["object_id"].tolist() == [5, 9]
