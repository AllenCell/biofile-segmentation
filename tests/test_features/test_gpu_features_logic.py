"""Unit tests for CPU-testable logic in GPU feature modules.

Covers:
- ISSUE 4: intensity-weighted centroid with geometric fallback when the
  intensity sum is zero (``weighted_centroid_with_geometric_fallback``).
- ISSUE 11: inclusive timepoint-stop detection that must not iterate one past
  the last mask file when filenames lack a ``T###`` pattern
  (``detect_timepoint_stop``).
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.features.gpu_features import compute_gpu_metrics, detect_timepoint_stop
from bfs2.features.gpu_measurements import weighted_centroid_with_geometric_fallback


def _legacy_compute_gpu_metrics(mask, image, metrics, voxel_volume_um3, voxel_xy_um, voxel_z_um):
    """Reference implementation: the original per-label CPU loop of
    ``compute_gpu_metrics`` (pre-vectorization).

    Kept verbatim in the test so the new vectorized CPU path can be checked for
    output parity (same keys + values within rounding tolerance) without a GPU.
    """
    results = {}
    labels = np.unique(mask)
    labels = labels[labels > 0]

    for label in labels:
        label_mask = mask == label
        label_int = int(label)
        obj = {}

        if "voxels" in metrics or "gpu_volume" in metrics:
            voxel_count = int(np.sum(label_mask))
            obj["gpu_voxels"] = voxel_count
            obj["gpu_volume_um3"] = voxel_count * voxel_volume_um3

        masked = image[label_mask]

        if "int_mean" in metrics:
            obj["gpu_int_mean"] = float(np.mean(masked))
        if "int_std" in metrics:
            obj["gpu_int_std"] = float(np.std(masked))
        if "int_median" in metrics:
            obj["gpu_int_median"] = float(np.median(masked))
        if "int_sum" in metrics:
            obj["gpu_int_sum"] = float(np.sum(masked))
        if "int_min" in metrics or "min" in metrics:
            obj["gpu_int_min"] = float(np.min(masked))
        if "int_max" in metrics or "max" in metrics:
            obj["gpu_int_max"] = float(np.max(masked))

        if "centroid" in metrics:
            z_coords, y_coords, x_coords = np.where(label_mask)
            intensities = image[label_mask]
            total_intensity = np.sum(intensities)
            if total_intensity > 0:
                obj["gpu_centroid_z_um"] = round(
                    float(np.sum(z_coords * intensities) / total_intensity) * voxel_z_um, 3
                )
                obj["gpu_centroid_y_um"] = round(
                    float(np.sum(y_coords * intensities) / total_intensity) * voxel_xy_um, 3
                )
                obj["gpu_centroid_x_um"] = round(
                    float(np.sum(x_coords * intensities) / total_intensity) * voxel_xy_um, 3
                )
            else:
                obj["gpu_centroid_z_um"] = round(float(np.mean(z_coords)) * voxel_z_um, 3)
                obj["gpu_centroid_y_um"] = round(float(np.mean(y_coords)) * voxel_xy_um, 3)
                obj["gpu_centroid_x_um"] = round(float(np.mean(x_coords)) * voxel_xy_um, 3)

        if "bbox" in metrics:
            z_coords, y_coords, x_coords = np.where(label_mask)
            obj["gpu_bbox_z_min_um"] = round(int(np.min(z_coords)) * voxel_z_um, 3)
            obj["gpu_bbox_z_max_um"] = round(int(np.max(z_coords)) * voxel_z_um, 3)
            obj["gpu_bbox_y_min_um"] = round(int(np.min(y_coords)) * voxel_xy_um, 3)
            obj["gpu_bbox_y_max_um"] = round(int(np.max(y_coords)) * voxel_xy_um, 3)
            obj["gpu_bbox_x_min_um"] = round(int(np.min(x_coords)) * voxel_xy_um, 3)
            obj["gpu_bbox_x_max_um"] = round(int(np.max(x_coords)) * voxel_xy_um, 3)

        results[label_int] = obj

    return results


def _build_synthetic_volume():
    """Small (Z, Y, X) labeled volume + intensity image with:

    - non-sequential labels (1, 3, 7) to exercise the relabel/searchsorted path,
    - a bright object and a graded object, and
    - a fully dark object (zero intensity) to exercise the geometric-centroid
      fallback.
    """
    mask = np.zeros((4, 6, 6), dtype=np.int32)
    image = np.zeros((4, 6, 6), dtype=np.float32)

    # Label 1: bright block in z=0..1, y=0..2, x=0..2 with graded intensity.
    mask[0:2, 0:3, 0:3] = 1
    image[0:2, 0:3, 0:3] = np.arange(2 * 3 * 3, dtype=np.float32).reshape(2, 3, 3) + 1.0

    # Label 3: block in z=2..3, y=3..5, x=3..5 with uniform-ish intensity.
    mask[2:4, 3:6, 3:6] = 3
    image[2:4, 3:6, 3:6] = np.array(
        [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0] * 2, dtype=np.float32
    ).reshape(2, 3, 3)

    # Label 7: dark object (intensity stays 0) -> geometric-centroid fallback.
    mask[0, 4:6, 0:2] = 7

    return mask, image


@pytest.mark.unit
def test_weighted_centroid_with_geometric_fallback_zero_intensity_uses_geometric():
    """Test that a label with zero intensity sum falls back to the geometric centroid."""
    # Label 0: normal weighted centroid; Label 1: zero intensity -> geometric.
    weighted_coord_sums = np.array([20.0, 0.0])
    intensity_sums = np.array([10.0, 0.0])
    # Label 1 has 4 voxels at coordinate-sum 12 -> geometric centroid 3.0.
    geometric_coord_sums = np.array([8.0, 12.0])
    voxel_counts = np.array([4.0, 4.0])

    result = weighted_centroid_with_geometric_fallback(
        weighted_coord_sums, intensity_sums, geometric_coord_sums, voxel_counts
    )

    # Label 0: 20 / 10 = 2.0 (intensity-weighted).
    assert result[0] == pytest.approx(2.0)
    # Label 1: geometric fallback 12 / 4 = 3.0, NOT a meaningless 0.
    assert result[1] == pytest.approx(3.0)


@pytest.mark.unit
def test_weighted_centroid_with_geometric_fallback_nonzero_intensity_uses_weighted():
    """Test that a label with nonzero intensity uses the weighted centroid."""
    weighted_coord_sums = np.array([30.0])
    intensity_sums = np.array([6.0])
    geometric_coord_sums = np.array([99.0])  # would give wrong answer if used
    voxel_counts = np.array([3.0])

    result = weighted_centroid_with_geometric_fallback(
        weighted_coord_sums, intensity_sums, geometric_coord_sums, voxel_counts
    )

    assert result[0] == pytest.approx(5.0)


@pytest.mark.unit
def test_weighted_centroid_with_geometric_fallback_zero_voxels_returns_zero():
    """Test that a label with zero voxels and zero intensity returns 0 (no div-by-zero)."""
    weighted_coord_sums = np.array([0.0])
    intensity_sums = np.array([0.0])
    geometric_coord_sums = np.array([0.0])
    voxel_counts = np.array([0.0])

    result = weighted_centroid_with_geometric_fallback(
        weighted_coord_sums, intensity_sums, geometric_coord_sums, voxel_counts
    )

    assert result[0] == 0.0


@pytest.mark.unit
def test_detect_timepoint_stop_no_t_pattern_returns_last_index():
    """Test that count-based detection returns len-1 (inclusive) not len."""
    stems = ["mask_a", "mask_b", "mask_c"]

    t_stop = detect_timepoint_stop(stems)

    # 3 files -> valid indices 0,1,2 -> inclusive stop is 2, NOT 3.
    assert t_stop == 2
    # range(0, t_stop + 1) must cover exactly the file indices.
    assert list(range(0, t_stop + 1)) == [0, 1, 2]


@pytest.mark.unit
def test_detect_timepoint_stop_with_t_pattern_returns_max_timepoint():
    """Test that T###-labelled filenames return the max timepoint."""
    stems = ["img_T000_masks", "img_T005_masks", "img_T002_masks"]

    t_stop = detect_timepoint_stop(stems)

    assert t_stop == 5


@pytest.mark.unit
def test_detect_timepoint_stop_empty_returns_none():
    """Test that an empty file list yields None."""
    assert detect_timepoint_stop([]) is None


@pytest.mark.unit
def test_run_feature_extraction_no_masks_returns_none_without_crash(tmp_path):
    """Test that an empty mask dir with t_stop=None returns None, not a TypeError."""
    from types import SimpleNamespace

    from bfs2.features.gpu_features import run_feature_extraction

    args = SimpleNamespace(
        raw=str(tmp_path / "raw"),
        masks=str(tmp_path),  # empty dir: no *.tif / *.tiff
        mask_pattern="{t:03d}_masks.tif",
        out=str(tmp_path / "out.csv"),
        channels="0",
        gpu_metrics="voxels",
        t_start=0,
        t_stop=None,
        voxel_xy_um=1.0,
        voxel_z_um=1.0,
        append=False,
    )

    # Must short-circuit before range(t_start, t_stop + 1) is evaluated.
    assert run_feature_extraction(args) is None


# ---------------------------------------------------------------------------
# Finding 6: vectorized compute_gpu_metrics CPU-path equivalence
# ---------------------------------------------------------------------------

_ALL_METRICS = [
    "voxels",
    "int_mean",
    "int_std",
    "int_median",
    "int_sum",
    "int_min",
    "int_max",
    "centroid",
    "bbox",
]


@pytest.fixture
def force_cpu_branch(monkeypatch):
    """Force compute_gpu_metrics down its CPU branch even if CuPy is installed."""
    import bfs2.features.gpu_features as gpu_features_mod

    monkeypatch.setattr(gpu_features_mod, "HAS_CUPY", False)


@pytest.mark.unit
def test_compute_gpu_metrics_cpu_matches_legacy_per_label(force_cpu_branch):
    """The vectorized CPU path returns the same keys/values as the legacy loop.

    Exercises the CPU branch (no GPU required) over a synthetic volume that
    includes non-sequential labels and a dark object (geometric-centroid
    fallback).
    """
    mask, image = _build_synthetic_volume()
    voxel_xy_um, voxel_z_um = 0.5, 2.0
    voxel_volume_um3 = voxel_xy_um * voxel_xy_um * voxel_z_um

    new = compute_gpu_metrics(mask, image, _ALL_METRICS, voxel_volume_um3, voxel_xy_um, voxel_z_um)
    legacy = _legacy_compute_gpu_metrics(mask, image, _ALL_METRICS, voxel_volume_um3, voxel_xy_um, voxel_z_um)

    # Same set of labels.
    assert set(new.keys()) == set(legacy.keys())

    for label, legacy_obj in legacy.items():
        new_obj = new[label]
        # Exact same metric keys per object.
        assert set(new_obj.keys()) == set(legacy_obj.keys()), f"key mismatch for label {label}"
        for key, legacy_val in legacy_obj.items():
            new_val = new_obj[key]
            if key == "gpu_voxels":
                assert new_val == legacy_val, f"{key} mismatch for label {label}"
                assert isinstance(new_val, int)
            else:
                # µm-rounded values are rounded to 3 decimals -> abs tol 1e-3 is
                # generous; raw intensity stats should match to ~float64 eps.
                assert new_val == pytest.approx(legacy_val, rel=1e-6, abs=1e-3), (
                    f"{key} mismatch for label {label}: new={new_val} legacy={legacy_val}"
                )


@pytest.mark.unit
def test_compute_gpu_metrics_cpu_dark_object_uses_geometric_centroid(force_cpu_branch):
    """A zero-intensity object falls back to its geometric centroid (not 0,0,0)."""
    mask, image = _build_synthetic_volume()
    voxel_xy_um, voxel_z_um = 1.0, 1.0
    voxel_volume_um3 = 1.0

    out = compute_gpu_metrics(mask, image, ["centroid", "int_sum"], voxel_volume_um3, voxel_xy_um, voxel_z_um)

    # Label 7 is dark (sum == 0): centroid is the geometric center of its voxels
    # at z=0, y in {4,5}, x in {0,1} -> (0.0, 4.5, 0.5).
    assert out[7]["gpu_int_sum"] == pytest.approx(0.0)
    assert out[7]["gpu_centroid_z_um"] == pytest.approx(0.0, abs=1e-3)
    assert out[7]["gpu_centroid_y_um"] == pytest.approx(4.5, abs=1e-3)
    assert out[7]["gpu_centroid_x_um"] == pytest.approx(0.5, abs=1e-3)


@pytest.mark.unit
def test_compute_gpu_metrics_cpu_subset_metrics_keys(force_cpu_branch):
    """Only the requested metric keys are emitted (no extras)."""
    mask, image = _build_synthetic_volume()

    out = compute_gpu_metrics(mask, image, ["voxels", "int_mean"], 1.0, 1.0, 1.0)

    for obj in out.values():
        assert set(obj.keys()) == {"gpu_voxels", "gpu_volume_um3", "gpu_int_mean"}


@pytest.mark.unit
def test_compute_gpu_metrics_empty_mask_returns_empty():
    """A background-only mask yields an empty result dict."""
    mask = np.zeros((3, 4, 4), dtype=np.int32)
    image = np.zeros((3, 4, 4), dtype=np.float32)

    assert compute_gpu_metrics(mask, image, _ALL_METRICS, 1.0, 1.0, 1.0) == {}
