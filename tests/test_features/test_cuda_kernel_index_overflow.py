"""Guardrail tests for 64-bit indexing in hand-written CUDA kernels.

The original failure mode: on a ~2.5 G-voxel 3D volume, the texture GLCM
kernels computed `int idx = z * height * width + y * width + x` with all
operands 32-bit signed. The product overflowed `INT_MAX` (~2.15 G), yielding
negative or wrapped offsets into `mask[idx]`, which CUDA reported as
`cudaErrorIllegalAddress` and poisoned the entire context — every subsequent
CUDA call in the process failed with the same error, producing cascades of
"0 feature keys" scenes.

We now cast to `long long` in the multiplications. These tests inspect the
kernel source strings at import time so a future edit that silently reverts
the cast trips the test before it trips a production GPU.
"""

from __future__ import annotations

import re

import pytest


@pytest.mark.unit
def test_texture_3d_kernels_use_64bit_flat_index():
    """The 3D GLCM kernels' `z * height * width` term must be 64-bit."""
    source = _get_texture_source()

    # Every 3D flat-index expression in a CUDA kernel should be declared
    # `long long`, otherwise it overflows on >2 G-voxel scenes.
    pattern = re.compile(
        r"int\s+(idx|nidx)\s*=\s*[^;]*z.*height.*width",
    )
    offenders = pattern.findall(source)
    assert not offenders, (
        f"3D texture kernel still uses int32 flat index; expected `long long idx = "
        f"(long long)z * height * width + ...`. Offending declarations: {offenders}"
    )

    # And confirm the 64-bit variant is present so we don't pass trivially.
    assert "long long idx = (long long)z * height * width" in source, (
        "3D GLCM kernel is missing the expected 64-bit flat-index declaration."
    )


@pytest.mark.unit
def test_texture_2d_kernels_use_64bit_flat_index():
    """The 2D GLCM kernels should also be 64-bit — large stitched 2D images
    can exceed INT_MAX."""
    source = _get_texture_source()
    pattern = re.compile(r"int\s+(idx|nidx)\s*=\s*[^;]*y\s*\*\s*width")
    offenders = pattern.findall(source)
    assert not offenders, f"2D texture kernel still uses int32 flat index for `y * width + x`. Offenders: {offenders}"


@pytest.mark.unit
def test_fused_stats_kernel_accepts_int64_n_elements():
    """The fused label-stats kernel must iterate 64-bit, and its `n_elements`
    parameter must be declared `long long` so CuPy's RawKernel argument casting
    stays in 64 bits."""
    # Read the file rather than importing the code string; the kernel is
    # defined inside `if GPU_AVAILABLE:` and is absent on CPU-only environments.
    source = _get_backend_source()
    assert "const long long n_elements" in source, (
        "fused_label_stats kernel still declares n_elements as int32; this "
        "silently truncates on volumes >2.15 G elements."
    )
    assert "for (long long i = gid;" in source, "fused_label_stats kernel loop counter must be 64-bit."


@pytest.mark.unit
def test_fused_stats_counts_is_64bit():
    """`counts` in fused_label_stats must be 64-bit so a label spanning more
    than INT_MAX voxels doesn't silently wrap the per-label pixel count.

    F9 vectorized the host path to ``cp.bincount`` (no more per-label kernel
    grid), but the count array must still be materialized as uint64.
    """
    source = _get_backend_source()
    assert "unsigned long long* counts" in source, (
        "fused_label_stats still declares `int* counts`; on >2 G-voxel scenes "
        "a single label's count would silently overflow."
    )
    assert "counts = counts_full[1:].astype(cp.uint64)" in source, (
        "F9 bincount path must materialize counts as uint64 so a label spanning "
        "more than INT_MAX voxels can't silently wrap."
    )


@pytest.mark.unit
def test_backend_glcm_optimized_uses_64bit_flat_index():
    """backend.py's `compute_glcm_optimized` 2D kernel must also use 64-bit
    flat indexing; a future revert to `int idx = y * width + x` would
    reintroduce the OOB on very large 2D images."""
    source = _get_backend_source()
    # Find the compute_glcm_optimized kernel section.
    assert "compute_glcm_optimized" in source, "compute_glcm_optimized kernel not found in backend.py"

    # Narrow check: within the optimized GLCM kernel string, no `int idx = ... y * width`.
    # The body is bounded by the kernel name and the next RawKernel declaration.
    opt_start = source.index("_glcm_kernel_optimized_code")
    opt_end = source.index("_glcm_kernel_optimized = cp.RawKernel")
    opt_body = source[opt_start:opt_end]

    pattern = re.compile(r"int\s+(idx|nidx)\s*=\s*[^;]*y\s*\*\s*width")
    offenders = pattern.findall(opt_body)
    assert not offenders, f"compute_glcm_optimized still uses int32 flat index. Offenders: {offenders}"
    assert "long long idx = (long long)y * width" in opt_body, (
        "compute_glcm_optimized must declare `long long idx = (long long)y * width + x`."
    )


@pytest.mark.unit
def test_fused_stats_host_path_uses_64bit_labels():
    """The vectorized fused-stats host path (F9) must promote label indices to
    int64 before ``cp.bincount`` so the count/reduction path stays 64-bit-safe
    on >2.15 G-voxel volumes (CuPy's default int promotion is int32)."""
    from pathlib import Path

    backend_path = Path(__file__).resolve().parents[2] / "bfs2" / "features" / "cp_measure_gpu" / "backend.py"
    source = backend_path.read_text()
    assert "lab = labels_flat[fg].astype(cp.int64, copy=False)" in source, (
        "compute_fused_label_stats must cast labels to int64 before bincount; "
        "otherwise the per-label reduction can truncate on huge volumes."
    )


@pytest.mark.unit
def test_compute_glcm_gpu_rejects_oversized_levels():
    """`compute_glcm_gpu` previously capped `shared_mem` to 48 KiB via
    `min(shared_mem_size, 48 * 1024)`, silently leaving the kernel writing
    past its allocated shared memory when `levels² * 4 > 48 KiB`. At the
    default `levels=256` this path walks 256 KiB of s_glcm entries while
    only 48 KiB are actually allocated — guaranteed cudaErrorIllegalAddress.

    The helper must now refuse oversized `levels` explicitly rather than
    silently corrupting memory.
    """
    source = _get_backend_source()

    # The silent clamp must be gone.
    assert "min(shared_mem_size, 48 * 1024)" not in source, (
        "compute_glcm_gpu still silently clamps shared_mem to 48 KiB; this is "
        "the exact pattern that caused cudaErrorIllegalAddress for levels=256."
    )

    # And an explicit size check must exist.
    assert "shared_mem_size > _GLCM_OPTIMIZED_SHARED_MEM_CAP" in source, (
        "compute_glcm_gpu must explicitly check shared_mem_size against the "
        "48 KiB cap and raise ValueError rather than silently clamping."
    )


def _get_texture_source() -> str:
    """Return the measuretexture.py source as a string.

    We read the file rather than accessing module attributes because the
    RawKernel source strings live inside `if GPU_AVAILABLE:` and aren't
    materialized on CPU-only boxes.
    """
    from pathlib import Path

    from bfs2.features.cp_measure_gpu import measuretexture as mt

    return Path(mt.__file__).read_text()


def _get_backend_source() -> str:
    """Return the backend.py source as a string."""
    from pathlib import Path

    from bfs2.features.cp_measure_gpu import backend

    return Path(backend.__file__).read_text()
