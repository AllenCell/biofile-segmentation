"""The GPU and CPU size/shape paths must emit the SAME feature columns (#654).

The CPU fallback fires on a GPU OOM, which depends on how much VRAM happened to be free
-- so a schema that differs between the two paths means the same code, settings and masks
yield a different feature set run to run. A classifier keyed on ``feature_names``, a table
concat, or a stored model then breaks silently. The reported run saw 976 vs 712 columns.
"""

import numpy as np
import pytest

pytest.importorskip("cp_measure")
from cp_measure.core.measureobjectsizeshape import get_sizeshape  # noqa: E402

from bfs2.features.cp_measure_gpu.measureobjectsizeshape import (  # noqa: E402
    _add_gpu_only_features_to_cpu,
    _sphericity_from_cpu,
)

CALIBRATED = (0.29, 0.108, 0.108)
UNCALIBRATED = (1.0, 1.0, 1.0)


def _labelled_volume():
    m = np.zeros((14, 40, 40), np.uint16)
    m[2:9, 4:16, 4:16] = 1
    m[5:12, 22:36, 22:36] = 2
    return m


def _cpu_features(masks, spacing):
    out = get_sizeshape(masks, np.zeros(masks.shape, np.float32), True, True, spacing)
    _add_gpu_only_features_to_cpu(out, spacing)
    return out


@pytest.mark.gpu
@pytest.mark.parametrize("spacing", [CALIBRATED, UNCALIBRATED])
def test_gpu_with_moments_matches_the_cpu_fallback_exactly(spacing):
    """Test on real hardware that the two paths emit an identical column set.

    Regression: cp_enable_sizeshape_moments was declared but never wired to
    include_moments, so the gate was unreachable and the GPU path emitted 192 fewer
    columns than the fallback regardless of config.
    """
    cupy = pytest.importorskip("cupy")
    if cupy.cuda.runtime.getDeviceCount() == 0:  # pragma: no cover
        pytest.skip("no CUDA device")
    from bfs2.features.cp_measure_gpu.measureobjectsizeshape import get_sizeshape_gpu

    masks = _labelled_volume()
    gpu = set(
        get_sizeshape_gpu(
            masks,
            np.zeros(masks.shape, np.float32),
            True,
            True,
            spacing,
            use_gpu=True,
            include_moments=True,
        )
    )
    cpu = set(_cpu_features(masks, spacing))
    assert gpu == cpu, f"GPU-only={sorted(gpu - cpu)}  CPU-only={sorted(cpu - gpu)}"


@pytest.mark.gpu
def test_moments_gate_off_is_the_192_column_gap():
    """Test that the gap the gate closes is exactly the moment feature set."""
    cupy = pytest.importorskip("cupy")
    if cupy.cuda.runtime.getDeviceCount() == 0:  # pragma: no cover
        pytest.skip("no CUDA device")
    from bfs2.features.cp_measure_gpu.measureobjectsizeshape import get_sizeshape_gpu
    from bfs2.features.cp_measure_gpu.sizeshape_moments import moment_feature_names

    masks = _labelled_volume()
    off = set(
        get_sizeshape_gpu(
            masks, np.zeros(masks.shape, np.float32), True, True, CALIBRATED, use_gpu=True, include_moments=False
        )
    )
    cpu = set(_cpu_features(masks, CALIBRATED))
    assert cpu - off == set(moment_feature_names())


@pytest.mark.unit
def test_cpu_fallback_supplies_sphericity():
    """Test that the fallback emits Sphericity, which cp_measure does not provide."""
    masks = _labelled_volume()
    raw = get_sizeshape(masks, np.zeros(masks.shape, np.float32), True, True, CALIBRATED)
    assert "Sphericity" not in raw, "cp_measure gained Sphericity; this shim is now redundant"
    sph = _sphericity_from_cpu(raw, CALIBRATED)
    assert np.all((sph > 0) & (sph <= 1.0)), "sphericity must lie in (0, 1] for solid objects"


@pytest.mark.unit
def test_micron_centroids_are_added_only_when_calibrated():
    """Test the calibration guard mirrors the GPU path, which omits them at (1, 1, 1)."""
    masks = _labelled_volume()
    cal = _cpu_features(masks, CALIBRATED)
    uncal = _cpu_features(masks, UNCALIBRATED)
    assert {"Center_X_um", "Center_Y_um", "Center_Z_um"} <= set(cal)
    assert not {"Center_X_um", "Center_Y_um", "Center_Z_um"} & set(uncal)


@pytest.mark.unit
def test_micron_centroids_scale_the_matching_axis():
    """Test the axis mapping: Center_X scales by the X spacing, not Z.

    Verified against the GPU path, which computes centroid_x * sx with spacing (z, y, x).
    A transposed mapping would put objects at silently wrong physical coordinates.
    """
    masks = np.zeros((20, 40, 60), np.uint16)
    masks[2:6, 10:14, 30:36] = 1
    spacing = (0.5, 0.2, 0.1)
    out = _cpu_features(masks, spacing)
    sz, sy, sx = spacing
    for axis, scale in (("X", sx), ("Y", sy), ("Z", sz)):
        assert np.allclose(
            np.asarray(out[f"Center_{axis}_um"], float),
            np.asarray(out[f"Center_{axis}"], float) * scale,
        ), axis


@pytest.mark.unit
def test_sphericity_scales_volume_by_the_voxel_volume():
    """Test the unit conversion: cp_measure Volume is a voxel COUNT, SurfaceArea is physical."""
    masks = _labelled_volume()
    raw = get_sizeshape(masks, np.zeros(masks.shape, np.float32), True, True, CALIBRATED)
    counts = [float((masks == lab).sum()) for lab in (1, 2)]
    assert np.allclose(np.asarray(raw["Volume"]), counts), "Volume is no longer a raw voxel count"
    expected = (np.pi ** (1 / 3)) * np.power(6.0 * np.asarray(raw["Volume"], float) * np.prod(CALIBRATED), 2 / 3)
    assert np.allclose(_sphericity_from_cpu(raw, CALIBRATED), expected / np.asarray(raw["SurfaceArea"], float))


@pytest.mark.unit
def test_zero_surface_area_yields_zero_not_a_divide_error():
    """Test the guard the GPU path has: surface_area == 0 must give 0, not inf/nan."""
    fake = {"Volume": np.array([10.0, 5.0]), "SurfaceArea": np.array([0.0, 2.0])}
    sph = _sphericity_from_cpu(fake, UNCALIBRATED)
    assert sph[0] == 0.0
    assert np.isfinite(sph).all()
