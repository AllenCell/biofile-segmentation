"""
Segmentation Step Functions for BFS2.

This module provides composable step functions for the segmentation pipeline,
allowing fine-grained control over each processing stage.

Each step function:
- Takes typed input dataclasses
- Returns typed output dataclasses
- Can be run independently or composed
- Supports progress callbacks
- Uses the unified GPU/CPU backend

Usage:
    from bfs2.segmentation.steps import (
        load_volume,
        detect_roi,
        preprocess_for_cellpose,
        run_cellpose_step,
        postprocess_masks,
    )

    # Run steps individually
    volume = load_volume(input_path, channel_index=0)
    roi = detect_roi(volume, method="percentile", percentile=95.0)
    preprocessed = preprocess_for_cellpose(volume, roi=roi)
    result = run_cellpose_step(preprocessed, model_type="cpsam", anisotropy=2.0)
    final = postprocess_masks(result, min_size=100)

    # Or use the pipeline wrapper
    from bfs2.segmentation.steps import SegmentationPipeline
    pipeline = SegmentationPipeline(config)
    result = pipeline.run(input_path)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.utils.path_utils import win_safe_path
from bfs2.utils.xp import xp_bincount, xp_sum, xp_unique

logger = logging.getLogger(__name__)

__all__ = [
    # Data classes
    "VolumeData",
    "ROIResult",
    "VolumePreprocessResult",
    "CellposeResult",
    "SegmentationStepResult",
    # Step functions
    "load_volume",
    "detect_roi",
    "preprocess_for_cellpose",
    "run_cellpose_step",
    "postprocess_masks",
    "filter_objects",
    # Pipeline
    "SegmentationPipeline",
    "SegmentationConfig",
]


@dataclass
class VolumeData:
    """Container for a loaded volume with metadata."""

    data: np.ndarray  # Shape: (Z, Y, X)
    path: Path
    dtype: np.dtype
    shape: tuple[int, ...]
    channel_index: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size


@dataclass
class ROIResult:
    """Result from ROI detection."""

    bbox: tuple[slice, slice, slice] | None  # (z_slice, y_slice, x_slice)
    detected: bool
    method: str
    threshold_value: float = 0.0
    original_shape: tuple[int, ...] = (0, 0, 0)
    roi_shape: tuple[int, ...] = (0, 0, 0)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class VolumePreprocessResult:
    """Result from preprocessing."""

    data: np.ndarray  # Preprocessed volume
    original_dtype: np.dtype
    normalization: str
    roi_applied: bool
    stretch_params: dict[str, float] = field(default_factory=dict)


@dataclass
class CellposeResult:
    """Result from Cellpose segmentation."""

    masks: np.ndarray  # Label image
    flows: np.ndarray | None  # Flow fields (if requested)
    diams: float  # Detected/used diameter
    model_type: str
    method: str  # "3d" or "2d_stitched"
    num_objects: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SegmentationStepResult:
    """Final result from segmentation pipeline."""

    masks: np.ndarray
    num_objects: int
    roi_used: bool
    roi_bbox: tuple[slice, slice, slice] | None
    processing_time: float
    steps_completed: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SegmentationConfig:
    """Configuration for segmentation pipeline."""

    # Model
    model_type: str = "cpsam"
    diameter: float | None = None

    # Method
    method: str = "2d_stitched"  # "3d" or "2d_stitched"
    use_gpu: bool = True
    batch_size: int = 32

    # Cellpose parameters
    flow_threshold: float = 0.4
    cellprob_threshold: float = 0.0
    min_size: int = 100

    # ROI detection
    roi_enable: bool = True
    roi_method: str = "percentile"
    roi_percentile: float = 95.0
    roi_padding: tuple[int, int, int] = (5, 20, 20)

    # Preprocessing
    preprocess_enable: bool = True
    percentile_low: float = 1.0
    percentile_high: float = 90.0
    normalize_3d: bool = True

    # Postprocessing
    filter_enable: bool = True
    min_z_slices: int = 4
    min_volume: int = 5000

    # Anisotropy — must be supplied explicitly (= voxel_z_um / voxel_xy_um).
    # Silent default removed; resolve via bfs2.config.voxel_sampling.
    anisotropy: float | None = None


def load_volume(
    path: str | Path,
    channel_index: int = 0,
    scene_index: int | None = None,
) -> VolumeData:
    """
    Load a volume from file.

    Supports ND2, CZI, TIFF, and other BioImage-compatible formats.

    Args:
        path: Path to image file
        channel_index: Channel to extract
        scene_index: Scene/position to load (None = first)

    Returns:
        VolumeData with loaded array and metadata
    """
    import time

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Volume not found: {path}")

    start_time = time.perf_counter()

    try:
        from bfs2.io.remote_file_utils import get_file_extension

        if get_file_extension(str(path)) == "nd2":
            # RemoteND2Reader, not BioImage: bioio routes ND2 through the `nd2`
            # package, which raises NotImplementedError on a file whose
            # experiment record never finalized. Falls through to the shared
            # ndim check and timing below, like every other branch.
            from bfs2.io.remote_file_utils import RemoteND2Reader

            with RemoteND2Reader(str(path)) as reader:
                data = reader.read_zstack(t=0, c=channel_index, s=scene_index or 0)
                # Explicitly heterogeneous across both branches: str, PhysicalPixelSizes
                # and list[str]. Without the annotation mypy infers a narrow value type
                # here and then rejects the bioio branch's physical_pixel_sizes.
                metadata: dict[str, Any] = {
                    "reader": "RemoteND2Reader",
                    "dims": f"T={reader.num_timepoints} C={reader.num_channels} Z={reader.num_z}",
                    "physical_pixel_sizes": None,
                    "channel_names": list(reader.channels),
                }
        else:
            from bioio import BioImage

            if path.suffix.lower() in (".tif", ".tiff"):
                # Force the tifffile reader for plain TIFFs so bioio does not first
                # probe bioio-ome-tiff, which fails to XML-parse tifffile's shaped-JSON
                # ImageDescription and logs a noisy per-file warning before falling back.
                import bioio_tifffile

                bio_image = BioImage(str(path), reader=bioio_tifffile.Reader)
            else:
                bio_image = BioImage(str(path))

            if scene_index is not None:
                bio_image.set_scene(scene_index)

            # Get specific channel
            if bio_image.dims.C > 1:
                data = bio_image.get_image_data("ZYX", C=channel_index)
            else:
                data = bio_image.get_image_data("ZYX")

            metadata = {
                "reader": "bioio",
                "dims": str(bio_image.dims),
                "physical_pixel_sizes": bio_image.physical_pixel_sizes,
                "channel_names": bio_image.channel_names,
            }

    except Exception:
        # Fallback to tifffile
        import tifffile

        data = tifffile.imread(str(path))
        data = np.squeeze(data)

        # Handle channel dimension if present
        if data.ndim == 4:
            data = data[channel_index]

        metadata = {"reader": "tifffile"}

    if data.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {data.shape}")

    load_time = time.perf_counter() - start_time
    metadata["load_time_seconds"] = load_time

    return VolumeData(
        data=data,
        path=path,
        dtype=data.dtype,
        shape=data.shape,
        channel_index=channel_index,
        metadata=metadata,
    )


def detect_roi(
    volume: VolumeData | np.ndarray,
    method: str = "percentile",
    percentile: float = 95.0,
    padding: tuple[int, int, int] = (5, 20, 20),
    min_component_size: int = 5000,
) -> ROIResult:
    """
    Detect region of interest in volume.

    Args:
        volume: Input volume data
        method: Detection method ("percentile", "otsu", "triangle")
        percentile: Percentile for threshold (if method="percentile")
        padding: Padding to add around detected ROI (Z, Y, X)
        min_component_size: Minimum connected component size

    Returns:
        ROIResult with bounding box and metadata
    """
    from .roi_detection import detect_roi_smart

    if isinstance(volume, VolumeData):
        data = volume.data
    else:
        data = volume

    original_shape = data.shape

    try:
        result = detect_roi_smart(
            volume=data,
            method=method,
            padding=padding,
            roi_percentile_value=percentile,
            roi_min_component_size=min_component_size,
        )
    except (ValueError, RuntimeError, MemoryError) as e:
        # Detection genuinely failed (bad threshold method, GPU/host OOM, CUDA
        # error) — fall back to the full volume, but say so. Programming errors
        # (TypeError, AttributeError) deliberately propagate: swallowing them
        # here is what disguised a wrong-arity call as "no ROI found".
        logger.warning("ROI detection failed (method=%s); using the full volume instead: %s", method, e)
        return ROIResult(
            bbox=None,
            detected=False,
            method=method,
            original_shape=original_shape,
            roi_shape=original_shape,
            metadata={"error": str(e)},
        )

    if result is None:
        # No ROI detected, use full volume
        return ROIResult(
            bbox=None,
            detected=False,
            method=method,
            original_shape=original_shape,
            roi_shape=original_shape,
        )

    # detect_roi_smart returns end-exclusive integer bounds, not slices, and
    # does not report the threshold it used (threshold_value stays at its default).
    z_min, z_max, y_min, y_max, x_min, x_max = result
    bbox = (slice(z_min, z_max), slice(y_min, y_max), slice(x_min, x_max))
    roi_shape = tuple(s.stop - s.start for s in bbox)

    return ROIResult(
        bbox=bbox,
        detected=True,
        method=method,
        original_shape=original_shape,
        roi_shape=roi_shape,
    )


def preprocess_for_cellpose(
    volume: VolumeData | np.ndarray,
    method: str = "2d_stitched",
    roi: ROIResult | None = None,
    percentile_low: float = 1.0,
    percentile_high: float = 90.0,
    normalize_3d: bool = True,
    invert: bool = False,
    smooth_radius: float = 0.0,
    sharpen_radius: float = 0.0,
) -> VolumePreprocessResult:
    """
    Preprocess volume for Cellpose segmentation.

    Args:
        volume: Input volume
        method: Segmentation method ("3d" or "2d_stitched")
        roi: ROI to apply (optional)
        percentile_low: Lower percentile for normalization
        percentile_high: Upper percentile for normalization
        normalize_3d: Use 3D normalization
        invert: Invert intensity
        smooth_radius: Gaussian smoothing radius
        sharpen_radius: Sharpening radius

    Returns:
        VolumePreprocessResult with normalized volume
    """
    from .percentile_stretch import preprocess_flow_volume, preprocess_stitched_volume

    if isinstance(volume, VolumeData):
        data = volume.data.copy()
        original_dtype = volume.dtype
    else:
        data = volume.copy()
        original_dtype = volume.dtype

    # Apply ROI if provided
    roi_applied = False
    if roi is not None and roi.bbox is not None:
        data = data[roi.bbox]
        roi_applied = True

    # Choose preprocessing based on method
    if method == "3d":
        processed = preprocess_flow_volume(
            data,
            percentile=(percentile_low, percentile_high),
            norm3D=normalize_3d,
            invert=invert,
            smooth_radius=smooth_radius,
            sharpen_radius=sharpen_radius,
        )
    else:  # 2d_stitched
        processed = preprocess_stitched_volume(
            data,
            percentile=(percentile_low, percentile_high),
            norm3D=normalize_3d,
            invert=invert,
            smooth_radius=smooth_radius,
            sharpen_radius=sharpen_radius,
        )

    return VolumePreprocessResult(
        data=processed,
        original_dtype=original_dtype,
        normalization=f"{method}_percentile",
        roi_applied=roi_applied,
        stretch_params={
            "percentile_low": percentile_low,
            "percentile_high": percentile_high,
            "normalize_3d": normalize_3d,
        },
    )


def _build_cellpose_model(model_type: str, use_gpu: bool) -> Any:
    """Build a Cellpose-4 model.

    ``models.Cellpose`` and the ``model_type=`` keyword were removed in Cellpose 4;
    the current constructor is ``CellposeModel(pretrained_model=..., gpu=...)``.
    """
    from cellpose import models

    return models.CellposeModel(pretrained_model=model_type, gpu=use_gpu)


def run_cellpose_step(
    volume: VolumePreprocessResult | np.ndarray,
    model_type: str = "cpsam",
    method: str = "2d_stitched",
    diameter: float | None = None,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    min_size: int = 100,
    batch_size: int = 32,
    anisotropy: float | None = None,
    use_gpu: bool = True,
    model: Any | None = None,
) -> CellposeResult:
    """
    Run Cellpose segmentation.

    Args:
        volume: Preprocessed volume
        model_type: Cellpose model type (used to build a model when `model` is None)
        method: "3d" or "2d_stitched"
        diameter: Must be None. Cellpose-SAM sizes objects itself and the
            `eval_*` wrappers take no diameter; a value here is rejected rather
            than silently dropped.
        flow_threshold: Flow error threshold
        cellprob_threshold: Cell probability threshold
        min_size: Minimum cell size
        batch_size: Batch size for 2D processing
        anisotropy: Z/XY anisotropy ratio
        use_gpu: Use GPU acceleration (used only when building a model)
        model: Pre-loaded Cellpose model (optional)

    Returns:
        CellposeResult with masks and metadata
    """
    if anisotropy is None:
        raise ValueError(
            "run_cellpose_step requires an explicit `anisotropy` value (= voxel_z_um / voxel_xy_um). "
            "Silent defaults were removed — see bfs2.config.voxel_sampling for the resolver."
        )
    if diameter is not None:
        raise ValueError(
            f"run_cellpose_step got diameter={diameter}, but the Cellpose-SAM wrappers "
            "(eval_3d_flows / eval_2d_stitched) accept no diameter — cpsam sizes objects itself. "
            "Pass diameter=None."
        )
    from .cellpose_wrapper import eval_2d_stitched, eval_3d_flows

    if isinstance(volume, VolumePreprocessResult):
        data = volume.data
    else:
        data = volume

    if model is None:
        model = _build_cellpose_model(model_type, use_gpu)

    if method == "3d":
        masks, flows, _styles = eval_3d_flows(
            model,
            volume=data,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            batch_size=batch_size,
            anisotropy=anisotropy,
            min_size=min_size,
        )
    else:  # 2d_stitched
        masks, flows, _styles = eval_2d_stitched(
            model,
            volume=data,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            batch_size=batch_size,
            anisotropy=anisotropy,
            min_size=min_size,
        )

    num_objects = len(np.unique(masks)) - 1  # Exclude background

    return CellposeResult(
        masks=masks,
        flows=flows,
        # cpsam does not report a diameter; 0.0 means "not reported".
        diams=0.0,
        model_type=model_type,
        method=method,
        num_objects=num_objects,
        metadata={
            "flow_threshold": flow_threshold,
            "cellprob_threshold": cellprob_threshold,
            "min_size": min_size,
            "anisotropy": anisotropy,
            "use_gpu": use_gpu,
        },
    )


def postprocess_masks(
    result: CellposeResult | np.ndarray,
    min_size: int = 100,
    fill_holes: bool = True,
) -> np.ndarray:
    """
    Postprocess segmentation masks.

    Object ids are preserved: objects smaller than ``min_size`` are zeroed,
    survivors keep the label they came in with. An object of exactly
    ``min_size`` voxels is kept, matching ``filter_objects(min_volume=...)``.

    Args:
        result: Cellpose result or label image (non-negative integer labels)
        min_size: Minimum object size in voxels (objects with fewer are dropped)
        fill_holes: Fill holes in objects

    Returns:
        Cleaned mask array
    """
    if isinstance(result, CellposeResult):
        masks = result.masks.copy()
    else:
        masks = result.copy()

    # Count voxels per label id and zero the ones below `min_size`.
    #
    # Do NOT use `skimage.morphology.remove_small_objects(min_size=...)`: in
    # scikit-image 0.26 `min_size` is deprecated and the decorator forwards its
    # value to the *inclusive* `max_size` threshold, so an object of exactly
    # `min_size` voxels is dropped (and a FutureWarning is raised on every call).
    #
    # Do NOT relabel by connected components afterwards either: on a label image
    # that binarises first, so every pair of touching nuclei is fused into one
    # object.
    if min_size > 0:
        counts = xp_bincount(masks.ravel())
        too_small = counts < min_size
        too_small[0] = False  # background is not an object
        masks[too_small[masks]] = 0

    return masks


def filter_objects(
    masks: np.ndarray,
    min_z_slices: int = 4,
    min_volume: int = 5000,
    max_volume: int | None = None,
) -> np.ndarray:
    """
    Filter objects based on size criteria.

    Object ids are preserved: rejected objects are zeroed, survivors keep the
    label they came in with. The result is therefore not contiguously labelled.

    Args:
        masks: Label image
        min_z_slices: Minimum z extent
        min_volume: Minimum voxel count
        max_volume: Maximum voxel count (None = no limit)

    Returns:
        Filtered mask array
    """
    from .postprocessing import filter_single_slice_objects

    # Filter by z extent. min_volume must be forwarded: the helper applies its
    # own default of 50 otherwise, so filter_objects(min_volume<50) silently
    # over-filters (a 24-voxel object was dropped at min_volume=10).
    filtered = filter_single_slice_objects(masks, min_z_slices=min_z_slices, min_volume=min_volume)
    if filtered is masks:
        filtered = masks.copy()

    # Filter by volume (GPU-accelerated if input is CuPy).
    # Zero out rejected labels in place — do NOT relabel by connected components
    # afterwards, because that binarises the mask and fuses every pair of
    # touching nuclei into a single object (and renumbers the survivors).
    labels = xp_unique(filtered)
    labels = labels[labels > 0]

    for label_id in labels:
        object_mask = filtered == label_id
        volume = xp_sum(object_mask)

        if volume < min_volume:
            filtered[object_mask] = 0
        elif max_volume is not None and volume > max_volume:
            filtered[object_mask] = 0

    return filtered


class SegmentationPipeline:
    """
    Composable segmentation pipeline.

    Wraps the step functions into a configurable pipeline.

    Usage:
        config = SegmentationConfig(
            model_type="cpsam",
            method="2d_stitched",
            use_gpu=True,
        )
        pipeline = SegmentationPipeline(config)
        result = pipeline.run(input_path)
    """

    def __init__(self, config: SegmentationConfig):
        self.config = config
        self._model = None

    def load_model(self) -> None:
        """Pre-load the Cellpose model."""
        self._model = _build_cellpose_model(self.config.model_type, self.config.use_gpu)

    def run(
        self,
        input_path: str | Path,
        channel_index: int = 0,
        progress_callback: Callable | None = None,
    ) -> SegmentationStepResult:
        """
        Run the full segmentation pipeline.

        Args:
            input_path: Path to input image
            channel_index: Channel to segment
            progress_callback: Optional progress callback

        Returns:
            SegmentationStepResult with final masks
        """
        import time

        start_time = time.perf_counter()
        steps_completed = []

        # Step 1: Load volume
        if progress_callback:
            progress_callback("segmentation", 0, 5, "Loading volume")

        volume = load_volume(input_path, channel_index=channel_index)
        steps_completed.append("load_volume")

        # Step 2: Detect ROI (optional)
        roi = None
        if self.config.roi_enable:
            if progress_callback:
                progress_callback("segmentation", 1, 5, "Detecting ROI")

            roi = detect_roi(
                volume,
                method=self.config.roi_method,
                percentile=self.config.roi_percentile,
                padding=self.config.roi_padding,
            )
            steps_completed.append("detect_roi")

        # Step 3: Preprocess
        if progress_callback:
            progress_callback("segmentation", 2, 5, "Preprocessing")

        if self.config.preprocess_enable:
            preprocessed = preprocess_for_cellpose(
                volume,
                method=self.config.method,
                roi=roi,
                percentile_low=self.config.percentile_low,
                percentile_high=self.config.percentile_high,
                normalize_3d=self.config.normalize_3d,
            )
            steps_completed.append("preprocess")
        else:
            data = volume.data
            if roi and roi.bbox:
                data = data[roi.bbox]
            preprocessed = VolumePreprocessResult(
                data=data,
                original_dtype=volume.dtype,
                normalization="none",
                roi_applied=roi is not None and roi.bbox is not None,
            )

        # Step 4: Run Cellpose
        if progress_callback:
            progress_callback("segmentation", 3, 5, "Running Cellpose")

        cellpose_result = run_cellpose_step(
            preprocessed,
            model_type=self.config.model_type,
            method=self.config.method,
            diameter=self.config.diameter,
            flow_threshold=self.config.flow_threshold,
            cellprob_threshold=self.config.cellprob_threshold,
            min_size=self.config.min_size,
            batch_size=self.config.batch_size,
            anisotropy=self.config.anisotropy,
            use_gpu=self.config.use_gpu,
            model=self._model,
        )
        steps_completed.append("cellpose")

        # Step 5: Postprocess and filter
        if progress_callback:
            progress_callback("segmentation", 4, 5, "Postprocessing")

        masks = postprocess_masks(cellpose_result, min_size=self.config.min_size)

        if self.config.filter_enable:
            masks = filter_objects(
                masks,
                min_z_slices=self.config.min_z_slices,
                min_volume=self.config.min_volume,
            )
            steps_completed.append("filter")

        if progress_callback:
            progress_callback("segmentation", 5, 5, "Complete")

        # Build result
        num_objects = len(np.unique(masks)) - 1

        return SegmentationStepResult(
            masks=masks,
            num_objects=num_objects,
            roi_used=roi is not None and roi.detected,
            roi_bbox=roi.bbox if roi else None,
            processing_time=time.perf_counter() - start_time,
            steps_completed=steps_completed,
            metadata={
                "config": self.config.__dict__,
                "input_path": str(input_path),
                "original_shape": volume.shape,
            },
        )


def run_segmentation_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    channel: str,
    model_type: str = "cpsam",
    diameter: float | None = None,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
    min_size: int = 100,
    use_gpu: bool = True,
    use_3d: bool = False,
    progress_callback: Callable | None = None,
) -> dict[str, Any]:
    """
    Run segmentation pipeline with simplified interface.

    This function provides compatibility with the api.py interface.

    Args:
        input_path: Path to input image
        output_dir: Output directory
        channel: Channel name
        model_type: Cellpose model type
        diameter: Cell diameter
        flow_threshold: Flow error threshold
        cellprob_threshold: Cell probability threshold
        min_size: Minimum cell size
        use_gpu: Use GPU acceleration
        use_3d: Use 3D method (vs 2D stitched)
        progress_callback: Progress callback

    Returns:
        Dictionary with segmentation results
    """
    import tifffile

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = SegmentationConfig(
        model_type=model_type,
        diameter=diameter,
        method="3d" if use_3d else "2d_stitched",
        use_gpu=use_gpu,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
        min_size=min_size,
    )

    pipeline = SegmentationPipeline(config)
    result = pipeline.run(input_path, progress_callback=progress_callback)

    # Save masks
    masks_path = output_dir / f"{channel}_masks.tif"
    tifffile.imwrite(win_safe_path(masks_path), result.masks.astype(np.uint32))

    return {
        "total_objects": result.num_objects,
        "num_timepoints": 1,
        "objects_per_timepoint": {0: result.num_objects},
        "masks_path": masks_path,
        "processing_time": result.processing_time,
    }
