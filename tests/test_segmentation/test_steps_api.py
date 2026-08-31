"""Tests for the public ``bfs2.segmentation.steps`` API.

Covers two defects:

* **C15** — five call sites in this module passed keyword arguments that the
  callees do not accept. ``detect_roi`` additionally swallowed the resulting
  ``TypeError`` behind ``except Exception`` and reported "no ROI found".
* **N02** — ``postprocess_masks`` / ``filter_objects`` relabelled by connected
  components, which binarises the label image and fuses touching nuclei.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest

from bfs2.segmentation import steps


def _two_touching_nuclei() -> np.ndarray:
    """Two labelled blocks sharing a face, with non-contiguous ids (5 and 9)."""
    masks = np.zeros((6, 10, 20), dtype=np.int32)
    masks[:, 2:8, 2:10] = 5
    masks[:, 2:8, 10:18] = 9
    return masks


def _two_separated_nuclei() -> np.ndarray:
    masks = np.zeros((6, 10, 20), dtype=np.int32)
    masks[:, 2:8, 2:8] = 5
    masks[:, 2:8, 12:18] = 9
    return masks


# ---------------------------------------------------------------------------
# N02 — label fusion / id preservation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_filter_objects_touching_nuclei_stay_separate():
    """Two touching objects survive filtering as two objects, not one."""
    masks = _two_touching_nuclei()

    out = steps.filter_objects(masks, min_z_slices=2, min_volume=10)

    assert sorted(np.unique(out).tolist()) == [0, 5, 9]


@pytest.mark.unit
def test_filter_objects_separated_nuclei_keep_original_ids():
    """Ids are preserved even when nothing touches (previously renumbered to 1,2)."""
    masks = _two_separated_nuclei()

    out = steps.filter_objects(masks, min_z_slices=2, min_volume=10)

    assert sorted(np.unique(out).tolist()) == [0, 5, 9]


@pytest.mark.unit
def test_filter_objects_min_volume_drops_only_the_small_object():
    """The min_volume branch still removes objects, and does not disturb survivors."""
    masks = np.zeros((6, 10, 20), dtype=np.int32)
    masks[:, 2:8, 2:10] = 5  # 6*6*8 = 288 voxels
    masks[:, 2:4, 10:12] = 9  # 6*2*2 = 24 voxels

    out = steps.filter_objects(masks, min_z_slices=2, min_volume=100)

    assert sorted(np.unique(out).tolist()) == [0, 5]


@pytest.mark.unit
def test_filter_objects_max_volume_drops_only_the_large_object():
    """The max_volume branch executes and is keyed on the volume, not the id."""
    masks = np.zeros((6, 10, 20), dtype=np.int32)
    masks[:, 2:8, 2:10] = 5  # 288 voxels
    masks[:, 2:6, 10:13] = 9  # 72 voxels

    out = steps.filter_objects(masks, min_z_slices=2, min_volume=1, max_volume=100)

    assert sorted(np.unique(out).tolist()) == [0, 9]


@pytest.mark.unit
def test_filter_objects_min_volume_below_the_helper_default_is_honoured():
    """min_volume must reach filter_single_slice_objects, whose own default is 50.

    Without forwarding, filter_objects(min_volume=10) silently dropped a 24-voxel
    object even though the caller asked to keep everything above 10.
    """
    masks = np.zeros((6, 10, 20), dtype=np.int32)
    masks[:, 2:8, 2:10] = 5  # 288 voxels
    masks[:, 2:4, 10:12] = 9  # 24 voxels — below the helper's default of 50

    out = steps.filter_objects(masks, min_z_slices=2, min_volume=10)

    assert sorted(np.unique(out).tolist()) == [0, 5, 9]


@pytest.mark.unit
def test_filter_objects_does_not_mutate_the_caller_array():
    masks = _two_touching_nuclei()
    before = masks.copy()

    steps.filter_objects(masks, min_z_slices=2, min_volume=1000)

    np.testing.assert_array_equal(masks, before)


@pytest.mark.unit
def test_filter_objects_copies_when_the_z_filter_returns_its_input(monkeypatch):
    """filter_single_slice_objects returns the input array when it finds no objects;
    filtering in place on that would corrupt the caller's array."""
    import bfs2.segmentation.postprocessing as postprocessing

    monkeypatch.setattr(postprocessing, "filter_single_slice_objects", lambda masks, **_kw: masks)

    masks = _two_touching_nuclei()
    before = masks.copy()

    out = steps.filter_objects(masks, min_z_slices=2, min_volume=1000)

    assert out is not masks
    np.testing.assert_array_equal(masks, before)
    assert np.unique(out).tolist() == [0]


@pytest.mark.unit
def test_postprocess_masks_touching_nuclei_stay_separate():
    """postprocess_masks must not relabel; it fused touching nuclei before."""
    masks = _two_touching_nuclei()

    out = steps.postprocess_masks(masks, min_size=1)

    assert sorted(np.unique(out).tolist()) == [0, 5, 9]


@pytest.mark.unit
def test_postprocess_masks_still_removes_small_objects():
    masks = np.zeros((6, 10, 20), dtype=np.int32)
    masks[:, 2:8, 2:10] = 5  # 288 voxels
    masks[:, 0:1, 15:16] = 9  # 1 voxel

    out = steps.postprocess_masks(masks, min_size=50)

    assert sorted(np.unique(out).tolist()) == [0, 5]


# ---------------------------------------------------------------------------
# CR01 — postprocess_masks must not use skimage's deprecated `min_size`
# ---------------------------------------------------------------------------


def _one_object_of(n_voxels: int, label: int = 7) -> np.ndarray:
    """A label image holding exactly one object of `n_voxels` voxels."""
    masks = np.zeros((4, 6, 8), dtype=np.int32)
    flat = masks.reshape(-1)
    flat[:n_voxels] = label
    return masks


@pytest.mark.unit
@pytest.mark.parametrize(
    ("size", "min_size", "survives"),
    [
        (24, 23, True),  # strictly larger than the threshold
        (24, 24, True),  # exactly the threshold — dropped by skimage 0.26
        (24, 25, False),  # strictly smaller than the threshold
        (1, 1, True),  # smallest possible object, threshold on the boundary
        (1, 2, False),
        (100, 100, True),  # the default min_size
        (99, 100, False),
    ],
)
def test_postprocess_masks_min_size_is_an_exclusive_threshold(size, min_size, survives):
    """An object of exactly `min_size` voxels is kept.

    scikit-image 0.26 forwards the deprecated `min_size=` to the *inclusive*
    `max_size` threshold, so `remove_small_objects` dropped equal-sized objects.
    """
    masks = _one_object_of(size)

    out = steps.postprocess_masks(masks, min_size=min_size)

    assert (7 in np.unique(out).tolist()) is survives
    if survives:
        assert int((out == 7).sum()) == size


@pytest.mark.unit
def test_postprocess_masks_emits_no_deprecation_warning():
    """The skimage `min_size=` path raises a FutureWarning on every call."""
    masks = _one_object_of(24)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        steps.postprocess_masks(masks, min_size=10)


@pytest.mark.unit
def test_postprocess_masks_min_size_zero_keeps_everything():
    masks = _one_object_of(3)

    out = steps.postprocess_masks(masks, min_size=0)

    np.testing.assert_array_equal(out, masks)


@pytest.mark.unit
def test_postprocess_masks_keeps_sparse_label_ids_and_drops_only_the_small_ones():
    """Ids are preserved (no renumbering) and only sub-threshold ids are zeroed."""
    masks = np.zeros((4, 6, 8), dtype=np.int32)
    flat = masks.reshape(-1)
    flat[0:10] = 3  # 10 voxels — dropped
    flat[10:30] = 40  # 20 voxels — kept (exactly min_size)
    flat[30:60] = 900  # 30 voxels — kept

    out = steps.postprocess_masks(masks, min_size=20)

    assert sorted(np.unique(out).tolist()) == [0, 40, 900]
    assert int((out == 40).sum()) == 20
    assert int((out == 900).sum()) == 30


@pytest.mark.unit
def test_postprocess_masks_does_not_mutate_the_caller_array():
    masks = _one_object_of(3)
    before = masks.copy()

    steps.postprocess_masks(masks, min_size=1000)

    np.testing.assert_array_equal(masks, before)


@pytest.mark.unit
def test_postprocess_masks_accepts_a_cellpose_result():
    masks = _one_object_of(24)
    result = steps.CellposeResult(
        masks=masks,
        flows=None,
        diams=0.0,
        model_type="cpsam",
        method="3d",
        num_objects=1,
    )
    before = masks.copy()

    out = steps.postprocess_masks(result, min_size=24)

    assert sorted(np.unique(out).tolist()) == [0, 7]
    np.testing.assert_array_equal(result.masks, before)


# ---------------------------------------------------------------------------
# C15 — call-site arity
# ---------------------------------------------------------------------------


def _blob_volume() -> np.ndarray:
    vol = np.zeros((20, 64, 64), dtype=np.uint16)
    vol[5:15, 20:40, 20:40] = 5000
    return vol


@pytest.mark.unit
def test_detect_roi_returns_a_usable_slice_bbox():
    """detect_roi previously always returned detected=False with a TypeError inside."""
    vol = _blob_volume()

    roi = steps.detect_roi(vol, method="percentile", percentile=95.0, padding=(1, 2, 2), min_component_size=10)

    assert roi.detected is True
    assert roi.metadata.get("error") is None
    assert roi.bbox is not None
    assert all(isinstance(s, slice) for s in roi.bbox)
    assert vol[roi.bbox].shape == roi.roi_shape
    # The ROI must actually contain the blob and be smaller than the volume.
    assert roi.roi_shape != roi.original_shape
    assert vol[roi.bbox].max() == 5000


@pytest.mark.unit
def test_detect_roi_accepts_a_volumedata_wrapper(tmp_path):
    vol = _blob_volume()
    wrapped = steps.VolumeData(data=vol, path=tmp_path / "x.tif", dtype=vol.dtype, shape=vol.shape)

    roi = steps.detect_roi(wrapped, method="percentile", percentile=95.0, min_component_size=10)

    assert roi.detected is True


@pytest.mark.unit
def test_detect_roi_passes_the_padding_tuple_through():
    """padding is a (z, y, x) tuple on both sides; it used to be split into three
    non-existent padding_z/y/x keywords."""
    vol = _blob_volume()

    tight = steps.detect_roi(vol, method="percentile", percentile=95.0, padding=(0, 0, 0), min_component_size=10)
    loose = steps.detect_roi(vol, method="percentile", percentile=95.0, padding=(3, 6, 6), min_component_size=10)

    assert tight.detected and loose.detected
    assert all(lo >= ti for lo, ti in zip(loose.roi_shape, tight.roi_shape))
    assert loose.roi_shape != tight.roi_shape


@pytest.mark.unit
def test_detect_roi_reraises_programming_errors(monkeypatch):
    """C18: a TypeError from the callee must surface, not be recorded as 'no ROI'."""
    import bfs2.segmentation.roi_detection as roi_detection

    def _boom(*_args, **_kwargs):
        raise TypeError("unexpected keyword argument 'percentile_value'")

    monkeypatch.setattr(roi_detection, "detect_roi_smart", _boom)

    with pytest.raises(TypeError):
        steps.detect_roi(_blob_volume(), method="percentile")


@pytest.mark.unit
def test_detect_roi_still_degrades_gracefully_on_a_real_failure(monkeypatch, caplog):
    """A genuine runtime failure still falls back to the full volume — but logs."""
    import bfs2.segmentation.roi_detection as roi_detection

    def _boom(*_args, **_kwargs):
        raise RuntimeError("CUDA error")

    monkeypatch.setattr(roi_detection, "detect_roi_smart", _boom)

    with caplog.at_level("WARNING", logger="bfs2.segmentation.steps"):
        roi = steps.detect_roi(_blob_volume(), method="percentile")

    assert roi.detected is False
    assert roi.bbox is None
    assert "CUDA error" in roi.metadata["error"]
    assert any("ROI detection failed" in r.message for r in caplog.records)


@pytest.mark.unit
def test_detect_roi_reports_no_roi_when_none_is_found(monkeypatch):
    import bfs2.segmentation.roi_detection as roi_detection

    monkeypatch.setattr(roi_detection, "detect_roi_smart", lambda *a, **k: None)

    roi = steps.detect_roi(_blob_volume(), method="percentile")

    assert roi.detected is False
    assert roi.bbox is None
    assert roi.roi_shape == roi.original_shape


@pytest.mark.unit
@pytest.mark.parametrize("method", ["3d", "2d_stitched"])
def test_preprocess_for_cellpose_runs_on_both_method_branches(method):
    """Both branches passed percentile_low/high/normalize_3d, which do not exist."""
    vol = _blob_volume()

    result = steps.preprocess_for_cellpose(
        vol, method=method, percentile_low=1.0, percentile_high=90.0, normalize_3d=True
    )

    assert result.data.shape == vol.shape
    assert result.roi_applied is False
    assert result.stretch_params["percentile_low"] == 1.0


@pytest.mark.unit
def test_preprocess_for_cellpose_applies_the_roi_crop():
    vol = _blob_volume()
    roi = steps.detect_roi(vol, method="percentile", percentile=95.0, padding=(1, 2, 2), min_component_size=10)

    result = steps.preprocess_for_cellpose(vol, method="2d_stitched", roi=roi)

    assert result.roi_applied is True
    assert result.data.shape == roi.roi_shape


@pytest.mark.unit
def test_preprocess_for_cellpose_percentiles_change_the_output():
    """Proves the percentile tuple actually reaches the callee.

    Requires cellpose: normalize_then_filter catches an ImportError and returns
    the ORIGINAL volume, so without it both percentile ranges produce identical
    output and this assertion cannot hold. CI installs requirements-ci.txt, which
    has no torch and therefore no cellpose — that is why this reddened both
    platforms rather than catching a real defect.
    """
    pytest.importorskip("cellpose")

    rng = np.random.default_rng(0)
    vol = rng.integers(0, 4000, (8, 32, 32), dtype=np.uint16)

    wide = steps.preprocess_for_cellpose(vol, method="2d_stitched", percentile_low=1.0, percentile_high=99.0)
    narrow = steps.preprocess_for_cellpose(vol, method="2d_stitched", percentile_low=40.0, percentile_high=60.0)

    assert not np.allclose(wide.data, narrow.data)


@pytest.mark.unit
@pytest.mark.parametrize("method", ["3d", "2d_stitched"])
def test_run_cellpose_step_binds_against_the_real_wrapper_signature(method):
    """The eval_* wrappers take (model, volume, ...) and no model_type/diameter/use_gpu."""
    from bfs2.segmentation.cellpose_wrapper import eval_2d_stitched, eval_3d_flows

    fn = eval_3d_flows if method == "3d" else eval_2d_stitched
    bound = inspect.signature(fn).bind(
        object(),
        volume=np.zeros((2, 4, 4), dtype=np.float32),
        flow_threshold=0.4,
        cellprob_threshold=0.0,
        batch_size=32,
        anisotropy=2.0,
        min_size=100,
    )
    assert "model" in bound.arguments


@pytest.mark.unit
@pytest.mark.parametrize("method", ["3d", "2d_stitched"])
def test_run_cellpose_step_calls_the_wrapper_with_supported_kwargs(monkeypatch, method):
    """Drive the real call site with a stub whose signature matches the wrapper."""
    import bfs2.segmentation.cellpose_wrapper as wrapper

    seen: dict = {}

    def _fake_eval(model, volume, **kwargs):
        seen["model"] = model
        seen["kwargs"] = kwargs
        masks = np.zeros(volume.shape, dtype=np.int32)
        masks[0, 0, 0] = 1
        return masks, None, None

    monkeypatch.setattr(wrapper, "eval_3d_flows", _fake_eval)
    monkeypatch.setattr(wrapper, "eval_2d_stitched", _fake_eval)

    sentinel = object()
    result = steps.run_cellpose_step(
        np.zeros((4, 8, 8), dtype=np.float32),
        method=method,
        anisotropy=2.5,
        min_size=100,
        model=sentinel,
    )

    assert seen["model"] is sentinel
    assert set(seen["kwargs"]) == {
        "flow_threshold",
        "cellprob_threshold",
        "batch_size",
        "anisotropy",
        "min_size",
    }
    assert seen["kwargs"]["anisotropy"] == 2.5
    assert result.num_objects == 1
    assert result.method == method


@pytest.mark.unit
def test_run_cellpose_step_builds_a_model_when_none_is_supplied(monkeypatch):
    import bfs2.segmentation.cellpose_wrapper as wrapper

    built: dict = {}

    def _fake_build(model_type, use_gpu):
        built["model_type"] = model_type
        built["use_gpu"] = use_gpu
        return "the-model"

    def _fake_eval(model, volume, **_kwargs):
        built["passed"] = model
        return np.zeros(volume.shape, dtype=np.int32), None, None

    monkeypatch.setattr(steps, "_build_cellpose_model", _fake_build)
    monkeypatch.setattr(wrapper, "eval_2d_stitched", _fake_eval)

    steps.run_cellpose_step(np.zeros((4, 8, 8), dtype=np.float32), model_type="cpsam", use_gpu=False, anisotropy=2.0)

    assert built == {"model_type": "cpsam", "use_gpu": False, "passed": "the-model"}


@pytest.mark.unit
def test_run_cellpose_step_rejects_a_diameter():
    with pytest.raises(ValueError, match="accept no diameter"):
        steps.run_cellpose_step(np.zeros((4, 8, 8), dtype=np.float32), anisotropy=2.0, diameter=30.0)


@pytest.mark.unit
def test_build_cellpose_model_uses_the_cellpose4_constructor(monkeypatch):
    """models.Cellpose and model_type= were removed in Cellpose 4."""
    models = pytest.importorskip("cellpose.models")

    captured: dict = {}

    class _FakeModel:
        def __init__(self, pretrained_model=None, gpu=False):
            captured["pretrained_model"] = pretrained_model
            captured["gpu"] = gpu

    monkeypatch.setattr(models, "CellposeModel", _FakeModel)

    steps._build_cellpose_model("cpsam", True)

    assert captured == {"pretrained_model": "cpsam", "gpu": True}
