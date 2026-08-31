"""GPU->CPU result transfers must be ordered after the compute that produced them.

``StreamPool`` hands out streams created with ``non_blocking=True``, which by
definition do NOT synchronize with the default stream. The measurement kernels
run on the default stream, so issuing ``cp.asnumpy`` inside ``with stream:``
without an intervening event let the copy start while the results were still
being written. The transfer then read whatever was in that memory and returned
it as the measurement — no exception, no warning, just wrong numbers.

``stream.synchronize()`` did not save it: that waits for the copy it just
issued, not for the compute the copy should have followed.

Observed on ``get_radial_zernikes_gpu``: the first call in a process was
correct and every later one returned garbage (a two-object volume came back as
``[0.0, 1.0]`` instead of ``[0.0107, 0.0356]``). The window widens under GPU
load, which is why it surfaced while a fine-tuning job had both cards at 99%.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from bfs2.features.cp_measure_gpu import backend


def _two_object_volume() -> tuple[np.ndarray, np.ndarray]:
    """A (Z, Y, X) volume with two labelled blobs and a smooth intensity ramp."""
    labels = np.zeros((5, 20, 20), dtype=np.int32)
    labels[1:5, 2:14, 2:14] = 1
    labels[2:5, 13:18, 13:18] = 2
    pixels = np.linspace(0.0, 1.0, labels.size, dtype=np.float32).reshape(labels.shape)
    return labels, pixels


@pytest.mark.gpu
def test_ensure_numpy_waits_for_the_compute_stream(skip_if_no_gpu):
    """Test that a transfer cannot overtake the compute that fills the array.

    Queues enough work on the compute stream that an unordered copy is very
    likely to run first, then checks the transferred values. Without the event
    this returns the pre-compute contents of freshly allocated memory.
    """
    size = 1 << 20
    for _ in range(8):
        source = cp.zeros(size, dtype=cp.float64)
        # Deep enough to still be in flight when an unordered copy would start.
        for _ in range(30):
            source += cp.arange(size, dtype=cp.float64) * 1e-6

        out = backend.ensure_numpy({"value": source})["value"]

        assert isinstance(out, np.ndarray)
        expected = np.arange(size, dtype=np.float64) * 1e-6 * 30
        np.testing.assert_allclose(out, expected, rtol=1e-9, err_msg="transfer overtook the compute stream")


@pytest.mark.gpu
def test_ensure_numpy_batch_waits_for_the_compute_stream(skip_if_no_gpu):
    """Same ordering requirement for the batch helper, which shares the pool."""
    size = 1 << 20
    for _ in range(8):
        source = cp.zeros(size, dtype=cp.float64)
        for _ in range(30):
            source += cp.arange(size, dtype=cp.float64) * 1e-6

        (out,) = backend.ensure_numpy_batch([source])

        expected = np.arange(size, dtype=np.float64) * 1e-6 * 30
        np.testing.assert_allclose(out, expected, rtol=1e-9, err_msg="batch transfer overtook the compute stream")


@pytest.mark.gpu
def test_repeated_gpu_zernikes_match_the_cpu_reference(skip_if_no_gpu):
    """Test the measurement that exposed the race, end to end.

    The first call in a process was always right; the corruption began at the
    second, because the pool round-robins a different stream each time. Twenty
    repeats therefore discriminate where one never could.
    """
    from bfs2.features.cp_measure_gpu.measureobjectintensitydistribution import get_radial_zernikes_gpu

    labels, pixels = _two_object_volume()
    spacing = {"voxel_z_um": 2.5, "voxel_xy_um": 1.0}

    reference = get_radial_zernikes_gpu(labels, pixels, zernike_degree=4, use_gpu=False, **spacing)
    keys = [k for k in reference if "Zernike3DInvariant" in k]
    assert keys

    for attempt in range(20):
        got = get_radial_zernikes_gpu(labels, pixels, zernike_degree=4, use_gpu=True, **spacing)
        for key in keys:
            np.testing.assert_allclose(
                got[key],
                reference[key],
                rtol=1e-9,
                err_msg=f"{key} diverged from the CPU reference on attempt {attempt}",
            )


@pytest.mark.gpu
def test_to_cpu_on_an_explicit_stream_waits_for_the_producer(skip_if_no_gpu):
    """Test the same ordering for ``to_cpu``'s optional stream.

    No caller passes a stream today, which is the only reason this never bit:
    the parameter is a loaded gun aimed at the same failure as ``ensure_numpy``.
    """
    from bfs2.features.cp_measure_gpu.backend import to_cpu

    stream = cp.cuda.Stream(non_blocking=True)
    size = 1 << 20
    for _ in range(8):
        source = cp.zeros(size, dtype=cp.float64)
        for _ in range(30):
            source += cp.arange(size, dtype=cp.float64) * 1e-6

        out = to_cpu(source, stream=stream)

        expected = np.arange(size, dtype=np.float64) * 1e-6 * 30
        np.testing.assert_allclose(out, expected, rtol=1e-9, err_msg="to_cpu overtook the producer stream")


@pytest.mark.gpu
def test_to_gpu_on_an_explicit_stream_is_visible_to_later_compute(skip_if_no_gpu):
    """Assert the upload contract: compute must not read before the copy lands.

    Honest caveat: this does NOT currently reproduce a failure. ``cp.asarray``
    from *pageable* host memory is effectively synchronous, so the unordered
    version passes too — unlike the ``to_cpu`` test above, which fails without
    its event. It is kept as a contract guard, because the moment a caller
    passes pinned host memory (the reason to use a stream at all) the copy
    becomes genuinely async and the missing event would corrupt the result.
    """
    from bfs2.features.cp_measure_gpu.backend import to_gpu

    stream = cp.cuda.Stream(non_blocking=True)
    host = np.arange(1 << 20, dtype=np.float64) * 1e-6
    for _ in range(8):
        device = to_gpu(host, stream=stream)
        # Consume it immediately on the default stream, as a kernel would.
        total = float((device * 2.0).sum())
        np.testing.assert_allclose(total, host.sum() * 2.0, rtol=1e-9, err_msg="compute read before the upload landed")


@pytest.mark.gpu
def test_ensure_numpy_handles_arrays_from_another_device(skip_if_no_gpu):
    """Test that a result allocated on a different device still transfers correctly.

    A multi-GPU CP run has one thread per device, and a result can outlive the
    device context that produced it. Copying it while another device is active
    would record the ordering event on the wrong device's stream — so it orders
    nothing — and, without peer access, raise ValueError instead.
    """
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("needs two CUDA devices")

    size = 1 << 18
    with cp.cuda.Device(0):
        on_zero = cp.arange(size, dtype=cp.float64) * 3.0
    with cp.cuda.Device(1):
        on_one = cp.arange(size, dtype=cp.float64) * 5.0

    # Active device deliberately differs from where `on_zero` lives.
    with cp.cuda.Device(1):
        out = backend.ensure_numpy({"zero": on_zero, "one": on_one})

    expected = np.arange(size, dtype=np.float64)
    np.testing.assert_allclose(out["zero"], expected * 3.0, rtol=1e-12)
    np.testing.assert_allclose(out["one"], expected * 5.0, rtol=1e-12)


@pytest.mark.gpu
def test_ensure_numpy_batch_handles_mixed_devices(skip_if_no_gpu):
    """Same cross-device requirement for the batch helper, plus CPU passthrough."""
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("needs two CUDA devices")

    size = 1 << 18
    with cp.cuda.Device(0):
        on_zero = cp.arange(size, dtype=cp.float64) * 3.0
    with cp.cuda.Device(1):
        on_one = cp.arange(size, dtype=cp.float64) * 5.0
    host = np.full(4, 7.0)

    with cp.cuda.Device(0):
        first, middle, last = backend.ensure_numpy_batch([on_one, host, on_zero])

    expected = np.arange(size, dtype=np.float64)
    np.testing.assert_allclose(first, expected * 5.0, rtol=1e-12)
    np.testing.assert_allclose(middle, host, rtol=1e-12)  # non-GPU entry untouched, in place
    np.testing.assert_allclose(last, expected * 3.0, rtol=1e-12)
