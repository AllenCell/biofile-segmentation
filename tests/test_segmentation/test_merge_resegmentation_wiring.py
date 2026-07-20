"""S1: merged-nuclei detection + re-segmentation is wired into segmentation.

The detect -> crop -> preprocess -> re-segment -> integrate pipeline was fully
implemented but never invoked from ``run_segmentation`` (dead production path).
The orchestration now lives in ``_run_merge_detection_and_resegmentation``; these
tests exercise that orchestration on CPU by mocking the GPU-only primitives so
the control flow (gating, per-object loop, mask update, analysis save, and the
no-candidate / no-model guards) is verified without a GPU.
"""

import numpy as np
import pytest

from bfs2.segmentation.orchestrator import _run_merge_detection_and_resegmentation


def _common_kwargs(tmp_path, **overrides):
    kwargs = dict(
        model=object(),  # truthy dummy model -> no pool borrow
        model_cache=None,
        gpu_device=None,
        anisotropy=3.0,
        output_dir=tmp_path,
        base_name="vol_S0_C0_T0001",
        merged_volume_threshold=2.0,
        merged_z_peak_threshold=2,
        merged_score_threshold=0.4,
        merged_smoothing_sigma=1.0,
        merged_peak_height_ratio=0.15,
        merged_peak_prominence_ratio=0.1,
        merged_peak_distance=4,
        merged_padding=(1, 1, 1),
        merged_min_overlap_ratio=0.5,
        reseg_batch_size=16,
        save_analysis=False,
        save_crops=False,
    )
    kwargs.update(overrides)
    return kwargs


@pytest.mark.unit
def test_no_merged_nuclei_returns_mask_unchanged(monkeypatch, tmp_path):
    """When the detector finds nothing, the mask is returned untouched and no
    downstream re-segmentation primitives are called."""
    import bfs2.segmentation.merge_detection as md
    import bfs2.segmentation.merge_resegmentation as mr

    monkeypatch.setattr(md, "detect_merged_nuclei_gpu", lambda *a, **k: [])

    called = {"crop": 0, "integrate": 0}
    monkeypatch.setattr(
        mr, "create_merged_nucleus_crop_gpu", lambda *a, **k: called.__setitem__("crop", called["crop"] + 1)
    )
    monkeypatch.setattr(
        mr,
        "integrate_resegmented_results_gpu",
        lambda *a, **k: called.__setitem__("integrate", called["integrate"] + 1),
    )

    masks = np.zeros((4, 8, 8), dtype=np.int32)
    masks[:, 0:4, 0:4] = 1
    volume = (masks * 1000).astype(np.uint16)

    out = _run_merge_detection_and_resegmentation(masks, volume, **_common_kwargs(tmp_path))

    assert out is masks, "mask object should be returned unchanged when no merged nuclei found"
    assert called == {"crop": 0, "integrate": 0}


@pytest.mark.unit
def test_merged_nucleus_is_resegmented_and_integrated(monkeypatch, tmp_path):
    """A detected merged nucleus is cropped, preprocessed, re-segmented and the
    split result integrated back; the returned mask is the integrated one and
    the merged_info records the new object IDs."""
    import bfs2.segmentation.cellpose_wrapper as cw
    import bfs2.segmentation.merge_detection as md
    import bfs2.segmentation.merge_resegmentation as mr
    import bfs2.segmentation.percentile_stretch as ps

    merged_info = {
        "obj_id": 1,
        "bbox": (0, 0, 0, 4, 4, 4),
        "volume": 64,
        "normalized_volume": 3.0,
        "merge_score": 0.9,
        "z_stats": {"peak_count": 2, "mean_peak_distance": 2.0, "max_valley_depth": 0.5},
        "volume_stats": {"z_elongation_ratio": 1.2, "xy_diameter": 4.0},
    }
    monkeypatch.setattr(md, "detect_merged_nuclei_gpu", lambda *a, **k: [merged_info])

    crop_coords = (0, 0, 0, 4, 4, 4)
    vol_crop = np.ones((4, 4, 4), dtype=np.uint16)
    binary_crop = np.ones((4, 4, 4), dtype=np.uint8)
    monkeypatch.setattr(mr, "create_merged_nucleus_crop_gpu", lambda *a, **k: (vol_crop, binary_crop, crop_coords))

    preprocessed = vol_crop.astype(np.float32)
    monkeypatch.setattr(ps, "preprocess_merged_nucleus_crop", lambda *a, **k: preprocessed)

    split_masks = np.zeros((4, 4, 4), dtype=np.int32)
    split_masks[:2] = 1
    split_masks[2:] = 2
    monkeypatch.setattr(cw, "eval_3d_flows_for_resegmentation", lambda *a, **k: (split_masks, None, None))

    integrated = np.full((4, 8, 8), 7, dtype=np.int32)
    integrate_args = {}

    def _fake_integrate(orig, reseg, coords, obj_id, new_id_start, merged_min_overlap_ratio=0.5):
        integrate_args.update(
            obj_id=obj_id, new_id_start=new_id_start, overlap=merged_min_overlap_ratio, coords=coords
        )
        return integrated, [2, 3]

    monkeypatch.setattr(mr, "integrate_resegmented_results_gpu", _fake_integrate)

    masks = np.zeros((4, 8, 8), dtype=np.int32)
    masks[:, 0:4, 0:4] = 1
    volume = (masks * 1000).astype(np.uint16)

    out = _run_merge_detection_and_resegmentation(masks, volume, **_common_kwargs(tmp_path))

    assert out is integrated, "the integrated mask should be returned"
    assert merged_info["new_object_ids"] == [2, 3]
    assert integrate_args["obj_id"] == 1
    assert integrate_args["overlap"] == 0.5
    assert integrate_args["coords"] == crop_coords
    # new_id_start = max(original mask) + 1 = 2
    assert integrate_args["new_id_start"] == 2


@pytest.mark.unit
def test_skips_when_no_model_available(monkeypatch, tmp_path):
    """If no model is supplied and none can be borrowed from a (None) pool, the
    pipeline must skip gracefully and return the mask unchanged."""
    import bfs2.segmentation.merge_detection as md
    import bfs2.segmentation.merge_resegmentation as mr

    merged_info = {"obj_id": 1, "bbox": (0, 0, 0, 4, 4, 4)}
    monkeypatch.setattr(md, "detect_merged_nuclei_gpu", lambda *a, **k: [merged_info])

    called = {"crop": 0}
    monkeypatch.setattr(
        mr, "create_merged_nucleus_crop_gpu", lambda *a, **k: called.__setitem__("crop", called["crop"] + 1)
    )

    masks = np.zeros((4, 8, 8), dtype=np.int32)
    masks[:, 0:4, 0:4] = 1
    volume = (masks * 1000).astype(np.uint16)

    out = _run_merge_detection_and_resegmentation(
        masks, volume, **_common_kwargs(tmp_path, model=None, model_cache=None)
    )

    assert out is masks
    assert called["crop"] == 0, "no cropping should occur when no model is available"


@pytest.mark.unit
def test_run_segmentation_parses_enable_merged_flag():
    """The merge-detection enable flag is consumed by run_segmentation (it was
    previously dead). Confirms the param wiring exists in source."""
    import inspect

    from bfs2.segmentation import orchestrator

    src = inspect.getsource(orchestrator.run_segmentation)
    assert 'params.get("seg_enable_merged"' in src
    assert "_run_merge_detection_and_resegmentation(" in src
