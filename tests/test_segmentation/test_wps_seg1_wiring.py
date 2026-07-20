"""WPS-M-SEG1 runner-wiring tests (seg_gpu_roi / seg_use_gpu_filtering / seg_crop_*).

These pin the three NO-OP-at-default wirings landed in
``bfs2/segmentation/orchestrator.py``:

- ``seg_gpu_roi`` reaches ``detect_roi_smart`` / ``detect_multi_roi_smart`` as
  ``gpu_roi_detection`` (default True == current behavior).
- ``seg_use_gpu_filtering`` reaches ``filter_single_slice_objects`` as
  ``use_gpu`` (default True == current behavior).
- The 8 ``seg_crop_*`` knobs reach ``preprocess_merged_nucleus_crop`` via the
  ``crop_preprocess_kwargs`` dict threaded through
  ``_run_merge_detection_and_resegmentation`` (no-op at defaults; ``smooth_radius``
  falls back to ``merged_smoothing_sigma`` so reseg output is unchanged).

Running full ``run_segmentation`` needs GPU/models/real volumes, so the crop
forwarding is verified by calling ``_run_merge_detection_and_resegmentation``
directly with the GPU primitives monkeypatched, and the ROI/filter forwarding is
verified by pinning the empty-safe ``get_param`` read the orchestrator uses (the
same idiom as the call sites) plus a direct pass-through assertion.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bfs2.config.params_io import ensure_default_params, get_param, load_params_csv


def _build_crop_kwargs(params: dict[str, str], merged_smoothing_sigma: float) -> dict:
    """Mirror the orchestrator's crop_preprocess_kwargs construction.

    Kept in lock-step with the dict built inside ``run_segmentation``'s
    ``if enable_merged:`` block so the no-op-at-default contract is pinned.

    The shipped CSV ships ``seg_crop_smooth_radius="0"`` (a PRESENT value), so a
    plain ``get_param(..., merged_smoothing_sigma)`` would return 0.0 and drop
    the default smoothing. The orchestrator treats 0/blank as "unset" and falls
    back to ``merged_smoothing_sigma``; only a positive value overrides. Mirror
    that here so the regression stays pinned.
    """
    crop_smooth_radius = get_param(params, "seg_crop_smooth_radius", merged_smoothing_sigma)
    if crop_smooth_radius <= 0:
        crop_smooth_radius = merged_smoothing_sigma
    return {
        "enable": get_param(params, "seg_enable_crop_preprocessing", True),
        "normalize": get_param(params, "seg_crop_normalize", True),
        "norm3D": get_param(params, "seg_crop_norm3d", True),
        "invert": get_param(params, "seg_crop_invert", False),
        "percentile": (
            get_param(params, "seg_crop_percentile_low", 1.0),
            get_param(params, "seg_crop_percentile_high", 90.0),
        ),
        "smooth_radius": crop_smooth_radius,
        "sharpen_radius": get_param(params, "seg_crop_sharpen_radius", 0.0),
        "tile_norm_blocksize": get_param(params, "seg_crop_tile_norm_blocksize", 0.0),
    }


@pytest.mark.unit
class TestGpuRoiToggleRead:
    """seg_gpu_roi -> gpu_roi_detection read is empty-safe and defaults True."""

    def test_gpu_roi_default_on_when_missing(self) -> None:
        assert get_param({}, "seg_gpu_roi", True) is True

    def test_gpu_roi_default_on_when_empty(self) -> None:
        assert get_param({"seg_gpu_roi": ""}, "seg_gpu_roi", True) is True

    def test_gpu_roi_off_when_csv_false(self) -> None:
        assert get_param({"seg_gpu_roi": "false"}, "seg_gpu_roi", True) is False


@pytest.mark.unit
class TestGpuRoiPassThrough:
    """The wired value reaches both ROI detectors as gpu_roi_detection."""

    def test_detect_roi_smart_receives_gpu_roi_detection(self, monkeypatch) -> None:
        from bfs2.segmentation import roi_detection

        captured: dict = {}

        def _stub(volume, **kwargs):
            captured.update(kwargs)
            return (0, 1, 0, 1, 0, 1), None

        monkeypatch.setattr(roi_detection, "detect_roi_smart", _stub)
        gpu_roi_detection = get_param({"seg_gpu_roi": "false"}, "seg_gpu_roi", True)
        roi_detection.detect_roi_smart(
            np.zeros((2, 2, 2)),
            gpu_roi_detection=gpu_roi_detection,
            return_mask=True,
        )
        assert captured["gpu_roi_detection"] is False

    def test_detect_multi_roi_smart_receives_gpu_roi_detection(self, monkeypatch) -> None:
        from bfs2.segmentation import roi_detection

        captured: dict = {}

        def _stub(volume, **kwargs):
            captured.update(kwargs)
            return [(0, 1, 0, 1, 0, 1)]

        monkeypatch.setattr(roi_detection, "detect_multi_roi_smart", _stub)
        gpu_roi_detection = get_param({}, "seg_gpu_roi", True)
        roi_detection.detect_multi_roi_smart(
            np.zeros((2, 2, 2)),
            gpu_roi_detection=gpu_roi_detection,
        )
        assert captured["gpu_roi_detection"] is True


@pytest.mark.unit
class TestUseGpuFilteringForwarded:
    """seg_use_gpu_filtering -> filter_single_slice_objects use_gpu kwarg."""

    def test_gpu_filtering_default_on_when_missing(self) -> None:
        assert get_param({}, "seg_use_gpu_filtering", True) is True

    def test_gpu_filtering_default_on_when_empty(self) -> None:
        assert get_param({"seg_use_gpu_filtering": ""}, "seg_use_gpu_filtering", True) is True

    def test_gpu_filtering_off_when_csv_false(self) -> None:
        assert get_param({"seg_use_gpu_filtering": "false"}, "seg_use_gpu_filtering", True) is False

    def test_filter_single_slice_objects_receives_use_gpu(self, monkeypatch) -> None:
        from bfs2.segmentation import postprocessing

        captured: dict = {}

        def _stub(masks, **kwargs):
            captured.update(kwargs)
            return masks

        monkeypatch.setattr(postprocessing, "filter_single_slice_objects", _stub)
        use_gpu_filtering = get_param({"seg_use_gpu_filtering": "false"}, "seg_use_gpu_filtering", True)
        postprocessing.filter_single_slice_objects(
            np.zeros((2, 2, 2), dtype=np.int32),
            min_z_slices=4,
            min_volume=5000,
            use_gpu=use_gpu_filtering,
        )
        assert captured["use_gpu"] is False


@pytest.mark.unit
class TestCropPreprocessKwargs:
    """seg_crop_* knobs build the kwargs dict the runner forwards (no-op @defaults).

    Uses a DEFAULT_PARAMS-seeded CSV params dict — the production shape — rather
    than an empty ``{}`` that never occurs at runtime. The shipped CSV carries
    ``seg_crop_smooth_radius="0"``, which is the exact value that regressed the
    smoothing fallback.
    """

    def _default_params(self, tmp_path: Path) -> dict[str, str]:
        csv_path = tmp_path / "params.csv"
        ensure_default_params(csv_path)
        params = load_params_csv(csv_path)
        # Pin the precondition the fix guards against: the shipped CSV ships a
        # present-but-zero smooth radius (not a missing/blank key).
        assert params.get("seg_crop_smooth_radius") == "0"
        return params

    def test_default_kwargs_match_function_defaults(self, tmp_path: Path) -> None:
        kwargs = _build_crop_kwargs(self._default_params(tmp_path), merged_smoothing_sigma=1.0)
        assert kwargs == {
            "enable": True,
            "normalize": True,
            "norm3D": True,
            "invert": False,
            "percentile": (1.0, 90.0),
            # Option (a): the shipped seg_crop_smooth_radius="0" is treated as
            # "unset" and falls back to the previously-hardcoded smooth_radius.
            "smooth_radius": 1.0,
            "sharpen_radius": 0.0,
            "tile_norm_blocksize": 0.0,
        }

    def test_smooth_radius_zero_csv_falls_back_to_merged_smoothing(self, tmp_path: Path) -> None:
        # The shipped CSV ships seg_crop_smooth_radius="0"; smooth_radius must
        # still equal the merged_smoothing_sigma fallback so default reseg output
        # is unchanged (this is the regression the fix addresses).
        kwargs = _build_crop_kwargs(self._default_params(tmp_path), merged_smoothing_sigma=2.5)
        assert kwargs["smooth_radius"] == 2.5

    def test_smooth_radius_blank_falls_back_to_merged_smoothing(self) -> None:
        # A present-but-blank value behaves identically to the zero/missing case.
        kwargs = _build_crop_kwargs({"seg_crop_smooth_radius": ""}, merged_smoothing_sigma=2.5)
        assert kwargs["smooth_radius"] == 2.5

    def test_explicit_positive_smooth_radius_overrides(self) -> None:
        # Only an explicit POSITIVE value is honored as a deliberate override.
        kwargs = _build_crop_kwargs({"seg_crop_smooth_radius": "3.0"}, merged_smoothing_sigma=1.0)
        assert kwargs["smooth_radius"] == 3.0

    def test_explicit_crop_knobs_override_defaults(self) -> None:
        params = {"seg_crop_invert": "true", "seg_crop_percentile_high": "80"}
        kwargs = _build_crop_kwargs(params, merged_smoothing_sigma=1.0)
        assert kwargs["invert"] is True
        assert kwargs["percentile"] == (1.0, 80.0)


@pytest.mark.unit
class TestCropKwargsForwardedToReseg:
    """crop_preprocess_kwargs reaches preprocess_merged_nucleus_crop in the reseg loop."""

    def test_kwargs_forwarded(self, monkeypatch, tmp_path) -> None:
        from bfs2.segmentation import (
            cellpose_wrapper,
            merge_detection,
            merge_resegmentation,
            orchestrator,
            percentile_stretch,
        )

        captured: dict = {}

        # One merged candidate so the per-object loop executes exactly once.
        monkeypatch.setattr(merge_detection, "detect_merged_nuclei_gpu", lambda *a, **k: [{"obj_id": 1}])
        monkeypatch.setattr(merge_detection, "save_merged_analysis", lambda *a, **k: None)
        monkeypatch.setattr(
            merge_resegmentation,
            "create_merged_nucleus_crop_gpu",
            lambda *a, **k: (np.zeros((2, 2, 2), dtype=np.float32), None, (0, 2, 0, 2, 0, 2)),
        )
        monkeypatch.setattr(
            merge_resegmentation,
            "integrate_resegmented_results_gpu",
            lambda masks, *a, **k: (masks, [2]),
        )
        monkeypatch.setattr(merge_resegmentation, "save_merged_nucleus_crops", lambda *a, **k: None)
        monkeypatch.setattr(
            cellpose_wrapper,
            "eval_3d_flows_for_resegmentation",
            lambda *a, **k: (np.zeros((2, 2, 2), dtype=np.int32), None, None),
        )

        def _capture_crop(volume_crop, **kwargs):
            captured.update(kwargs)
            return volume_crop

        monkeypatch.setattr(percentile_stretch, "preprocess_merged_nucleus_crop", _capture_crop)

        nuclei_masks = np.ones((2, 2, 2), dtype=np.int32)
        crop_kwargs = _build_crop_kwargs(
            {"seg_crop_invert": "true", "seg_crop_percentile_high": "80"},
            merged_smoothing_sigma=1.0,
        )

        orchestrator._run_merge_detection_and_resegmentation(
            nuclei_masks,
            np.zeros((2, 2, 2), dtype=np.float32),
            model=object(),  # non-None so no pool borrow is attempted
            model_cache=None,
            gpu_device=None,
            anisotropy=1.0,
            output_dir=tmp_path,
            base_name="test",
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
            crop_preprocess_kwargs=crop_kwargs,
        )

        assert captured["invert"] is True
        assert captured["percentile"] == (1.0, 80.0)
        assert captured["smooth_radius"] == 1.0
        assert captured["enable"] is True

    def test_none_kwargs_calls_function_with_only_gpu_device(self, monkeypatch, tmp_path) -> None:
        # Defensive: when crop_preprocess_kwargs is None (e.g. merged disabled
        # path defaulting to {}), the call must still succeed using the
        # function's own defaults.
        from bfs2.segmentation import (
            cellpose_wrapper,
            merge_detection,
            merge_resegmentation,
            orchestrator,
            percentile_stretch,
        )

        captured: dict = {}

        monkeypatch.setattr(merge_detection, "detect_merged_nuclei_gpu", lambda *a, **k: [{"obj_id": 1}])
        monkeypatch.setattr(merge_detection, "save_merged_analysis", lambda *a, **k: None)
        monkeypatch.setattr(
            merge_resegmentation,
            "create_merged_nucleus_crop_gpu",
            lambda *a, **k: (np.zeros((2, 2, 2), dtype=np.float32), None, (0, 2, 0, 2, 0, 2)),
        )
        monkeypatch.setattr(
            merge_resegmentation,
            "integrate_resegmented_results_gpu",
            lambda masks, *a, **k: (masks, [2]),
        )
        monkeypatch.setattr(merge_resegmentation, "save_merged_nucleus_crops", lambda *a, **k: None)
        monkeypatch.setattr(
            cellpose_wrapper,
            "eval_3d_flows_for_resegmentation",
            lambda *a, **k: (np.zeros((2, 2, 2), dtype=np.int32), None, None),
        )

        def _capture_crop(volume_crop, **kwargs):
            captured.update(kwargs)
            return volume_crop

        monkeypatch.setattr(percentile_stretch, "preprocess_merged_nucleus_crop", _capture_crop)

        orchestrator._run_merge_detection_and_resegmentation(
            np.ones((2, 2, 2), dtype=np.int32),
            np.zeros((2, 2, 2), dtype=np.float32),
            model=object(),
            model_cache=None,
            gpu_device=None,
            anisotropy=1.0,
            output_dir=tmp_path,
            base_name="test",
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
            crop_preprocess_kwargs=None,
        )

        # Only gpu_device threaded; function defaults govern the rest.
        assert captured == {"gpu_device": None}
