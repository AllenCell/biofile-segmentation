"""Regression tests for the 2D-only radial measurements (N07, N08).

N07: ``get_radial_zernikes_gpu`` read ``coords[0]``/``coords[1]`` as the y/x
axes. On a ``(Z, Y, X)`` mask that made Z the y axis, Y the x axis, and dropped
X entirely -- it returned a full set of silently-wrong Zernike magnitudes and
phases with no error at all.

N08: ``get_radial_distribution_gpu`` builds a 2-axis ``cp.mgrid`` and therefore
always died on 3D input with a bare ``IndexError``, which the measurement
wrapper logged as "Radial distribution measurement failed" -- indistinguishable
from a real defect.

Both now raise ``NotImplementedError`` with an actionable message, and the
wrapper reports them as skipped rather than failed. Upstream ``cp_measure`` has
no 3D definition for either measurement -- measured against the installed build,
``get_radial_zernikes`` and ``get_radial_distribution`` each return ``{}`` on a
3D mask -- so there is no reference implementation a 3D result could be
validated against.

Note the pre-fix behaviour differed by backend, which is why both ``use_gpu``
values are exercised below: on 3D input ``use_gpu=False`` delegated to
``cp_measure`` and returned ``{}`` silently, while the GPU path returned 60
wrong Zernike columns and raised a bare ``IndexError`` for the distribution.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from bfs2.features.cp_measure_gpu.measureobjectintensitydistribution import (
    get_radial_distribution_gpu,
    get_radial_zernikes_gpu,
)


def _volume(shape=(5, 20, 20)):
    rng = np.random.default_rng(0)
    labels = np.zeros(shape, dtype=np.int32)
    labels[1:4, 4:12, 4:12] = 1
    labels[1:4, 13:18, 13:18] = 2
    return labels, rng.random(shape)


@pytest.mark.unit
@pytest.mark.parametrize("use_gpu", [False, None])
@pytest.mark.parametrize("shape", [(5, 20, 20), (2, 8, 8), (3, 4, 6, 6)])
def test_get_radial_zernikes_gpu_rejects_non_2d(use_gpu, shape):
    """3D/4D masks are refused instead of silently reading Z as the y axis."""
    labels, pixels = _volume(shape)

    with pytest.raises(NotImplementedError) as exc:
        get_radial_zernikes_gpu(labels, pixels, use_gpu=use_gpu)

    assert "2D-only" in str(exc.value)
    assert str(labels.ndim) in str(exc.value)


@pytest.mark.unit
@pytest.mark.parametrize("use_gpu", [False, None])
@pytest.mark.parametrize("shape", [(5, 20, 20), (2, 8, 8), (3, 4, 6, 6)])
def test_get_radial_distribution_gpu_rejects_non_2d(use_gpu, shape):
    """3D/4D masks raise NotImplementedError, not a bare IndexError."""
    labels, pixels = _volume(shape)

    with pytest.raises(NotImplementedError) as exc:
        get_radial_distribution_gpu(labels, pixels, use_gpu=use_gpu)

    assert "2D-only" in str(exc.value)


@pytest.mark.unit
@pytest.mark.parametrize("scaled", [True, False])
def test_get_radial_distribution_gpu_still_accepts_2d(scaled):
    """The 2D path is untouched by the guard."""
    labels, pixels = _volume()
    result = get_radial_distribution_gpu(labels[2], pixels[2], scaled=scaled, use_gpu=False)

    assert result
    assert all(isinstance(v, np.ndarray) for v in result.values())


@pytest.mark.unit
def test_get_radial_zernikes_gpu_still_accepts_2d():
    """The 2D path is untouched by the guard."""
    labels, pixels = _volume()
    result = get_radial_zernikes_gpu(labels[2], pixels[2], use_gpu=False)

    assert result


@pytest.mark.gpu
def test_get_radial_zernikes_gpu_2d_matches_cpu_reference_shape():
    """On 2D input the GPU Zernikes cover the reference feature set, one finite value per object.

    Only the *structure* is asserted, not the numbers. The GPU path is an
    independent simplified reimplementation (centroid + max-radius normalisation,
    ``arctan2(vr, vi)``, ``/ area`` scaling) rather than a port of centrosome's
    algorithm, so it does not reproduce ``cp_measure``'s values: magnitudes
    diverge on some object shapes (~2.6e-2 on the 8x8 object below) and 25 of the
    30 phases differ even on objects whose magnitudes agree to 1e-16. Asserting
    numeric equality would require rewriting
    ``bfs2/features/cp_measure_gpu/measureobjectintensitydistribution.py``, which
    is out of scope here.
    """
    pytest.importorskip("cupy")
    from cp_measure.core.measureobjectintensitydistribution import get_radial_zernikes

    from bfs2.features.cp_measure_gpu.backend import GPU_AVAILABLE

    if not GPU_AVAILABLE:
        pytest.skip("CuPy unavailable")

    labels, pixels = _volume()
    gpu = get_radial_zernikes_gpu(labels[2], pixels[2], use_gpu=True)
    cpu = get_radial_zernikes(labels[2], pixels[2])

    assert set(gpu) == set(cpu)
    for key, reference in cpu.items():
        value = np.asarray(gpu[key], dtype=float)
        # Two labelled objects in ``_volume()`` -> one value each, same as the reference.
        assert value.shape == np.asarray(reference).shape == (2,)
        assert np.all(np.isfinite(value))


@pytest.mark.unit
def test_wrapper_reports_radial_measurements_as_skipped_not_failed(caplog, monkeypatch):
    """A 3D run logs 'skipped', never 'measurement failed', for both radials."""
    pytest.importorskip("cp_measure")

    from bfs2.features import cp_measure_wrapper
    from bfs2.features.cp_measure_wrapper import CPMeasureConfig, run_cp_measurements

    labels, pixels = _volume()

    real_core = cp_measure_wrapper.get_core_measurements

    def patched_core():
        funcs = dict(real_core())
        funcs["radial_distribution"] = get_radial_distribution_gpu
        funcs["radial_zernikes"] = get_radial_zernikes_gpu
        return funcs

    monkeypatch.setattr(cp_measure_wrapper, "get_core_measurements", patched_core)

    config = CPMeasureConfig(
        use_gpu=False,
        enable_intensity=False,
        enable_sizeshape=False,
        enable_zernike=False,
        enable_ferret=False,
        enable_texture=False,
        enable_granularity=False,
        enable_radial_distribution=True,
        enable_radial_zernikes=True,
    )

    with caplog.at_level(logging.INFO, logger=cp_measure_wrapper.logger.name):
        results = run_cp_measurements(labels, pixels, config)

    text = caplog.text
    assert "Radial distribution skipped (unsupported input)" in text
    assert "Radial Zernikes skipped (unsupported input)" in text
    assert "measurement failed" not in text
    # No silently-wrong Zernike columns were emitted for the 3D volume.
    assert not [k for k in results if "Zernike" in k]
