"""The nuclei fragment merge runs BEFORE nuclei/cyto harmonization inside run_segmentation."""

from __future__ import annotations

import numpy as np
import pytest

import bfs2.segmentation.orchestrator as orch


def _run(monkeypatch, tmp_path, run_cyto: bool, calls: list):
    nuclei = np.zeros((4, 8, 8), dtype=np.uint16)
    nuclei[:, 1:3, 1:3] = 1
    nuclei[:, 5:7, 5:7] = 2
    cyto = (nuclei > 0).astype(np.uint16)

    monkeypatch.setattr(
        orch, "load_preprocess_crop", lambda _d, _b, suffix: (cyto if "cyto" in suffix else nuclei).copy()
    )
    monkeypatch.setattr(orch, "load_segmentation_metadata", lambda *a, **k: None)
    monkeypatch.setattr(orch, "read_volume_shape", lambda *a, **k: None)

    def fake_merge(masks, params, label="nuclei", intensity_path=None):
        calls.append(("merge", intensity_path))
        return np.where(masks > 0, 7, 0).astype(masks.dtype)  # "merged" into one label

    def fake_harmonize(nuclei_masks, cyto_masks, **kwargs):
        calls.append(("harmonize", sorted(np.unique(nuclei_masks).tolist())))
        return nuclei_masks, cyto_masks

    monkeypatch.setattr(orch, "apply_fragment_merge", fake_merge)
    monkeypatch.setattr(orch, "harmonize_nuclei_cell_masks_fast", fake_harmonize)

    params = {
        "seg_load_from_seg_crops": "True",
        "seg_run_nuclei": "True",
        "seg_run_cyto": str(run_cyto),
        "seg_relabel_mode": "cell_by_nuclei",
        "voxel_xy_um": "0.145",
        "voxel_z_um": "0.145",
    }
    nuc_file = tmp_path / "img_C1_T0001.tif"
    cyto_file = tmp_path / "img_C0_T0001.tif" if run_cyto else None
    return orch.run_segmentation(
        raw_path=str(tmp_path / "img.tif"),
        project_root=str(tmp_path),
        params=params,
        nuclei_input_override=nuc_file,
        cyto_input_override=cyto_file,
        output_dir_override=str(tmp_path),
        merge_fragments=True,
        fragment_merge_intensity_path=nuc_file,
    )


@pytest.mark.unit
def test_run_segmentation_merge_before_harmonize_pairs_final_nuclei(monkeypatch, tmp_path):
    calls: list = []
    nuclei, _, _, _ = _run(monkeypatch, tmp_path, run_cyto=True, calls=calls)

    assert [c[0] for c in calls] == ["merge", "harmonize"]
    assert calls[1][1] == [0, 7], "harmonization must see the merged nuclei"
    assert calls[0][1] == tmp_path / "img_C1_T0001.tif"
    assert sorted(np.unique(nuclei).tolist()) == [0, 7]


@pytest.mark.unit
def test_run_segmentation_nuclei_only_merges_once_without_harmonize(monkeypatch, tmp_path):
    calls: list = []
    nuclei, cyto, _, _ = _run(monkeypatch, tmp_path, run_cyto=False, calls=calls)

    assert [c[0] for c in calls] == ["merge"]
    assert cyto is None
    assert sorted(np.unique(nuclei).tolist()) == [0, 7]


@pytest.mark.unit
def test_run_segmentation_does_not_merge_unless_asked(monkeypatch, tmp_path):
    calls: list = []
    monkeypatch.setattr(orch, "apply_fragment_merge", lambda *a, **k: calls.append("merge"))
    nuclei = np.ones((2, 4, 4), dtype=np.uint16)
    monkeypatch.setattr(orch, "load_preprocess_crop", lambda *a, **k: nuclei.copy())
    monkeypatch.setattr(orch, "load_segmentation_metadata", lambda *a, **k: None)
    monkeypatch.setattr(orch, "read_volume_shape", lambda *a, **k: None)
    out, _, _, _ = orch.run_segmentation(
        raw_path=str(tmp_path / "img.tif"),
        project_root=str(tmp_path),
        params={
            "seg_load_from_seg_crops": "True",
            "seg_run_cyto": "False",
            "voxel_xy_um": "0.145",
            "voxel_z_um": "0.145",
        },
        output_dir_override=str(tmp_path),
    )
    assert calls == []
    assert np.array_equal(out, nuclei)
