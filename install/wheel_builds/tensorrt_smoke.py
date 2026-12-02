"""Smoke-test a BFS-built cp314t `tensorrt` bindings wheel in a fresh venv.

Run after installing the wheel, which pulls tensorrt-cu13-libs from pypi.nvidia.com:

    python tensorrt_smoke.py <expected tensorrt version>

It imports tensorrt, checks the version, and checks that libnvinfer was loaded from
the tensorrt_libs package: the PyPI runtime that 3.13/3.14 installs use too, so the
engine builder is the same binary on every interpreter. Importing needs no GPU.
When a CUDA device is visible it also creates a Builder and builds, serializes and
deserializes a one-layer engine; without one it stops after the import checks.

The binding module does not declare Py_MOD_GIL_NOT_USED, so CPython turns the GIL
back on at import; the script reports that state rather than asserting it.
"""

from __future__ import annotations

import ctypes
import os
import sys

NVINFER = "nvinfer_11.dll" if sys.platform == "win32" else "libnvinfer.so.11"
CUDA_DRIVER = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"


def loaded_library(name: str) -> str | None:
    """Path this process loaded `name` from, or None when it is not loaded."""
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetModuleHandleW.restype = ctypes.c_void_p
        kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        kernel32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
        handle = kernel32.GetModuleHandleW(name)
        if not handle:
            return None
        buf = ctypes.create_unicode_buffer(32768)
        kernel32.GetModuleFileNameW(handle, buf, len(buf))
        return buf.value
    with open("/proc/self/maps", encoding="utf-8") as maps:
        for line in maps:
            path = line.rstrip("\n").split(maxsplit=5)[-1]
            if os.path.basename(path) == name:
                return path
    return None


def cuda_device_count() -> int:
    """Devices the CUDA driver reports, 0 when there is no driver or no device."""
    try:
        cuda = ctypes.CDLL(CUDA_DRIVER)
    except OSError:
        return 0
    count = ctypes.c_int(0)
    if cuda.cuInit(0) != 0 or cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
        return 0
    return count.value


def build_tiny_engine(trt) -> int:
    """Build and deserialize a one-ReLU engine; return its I/O tensor count."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # Same network flags as bfs2/segmentation/trt_compile.py.
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    x = network.add_input("x", trt.float32, (1, 8))
    network.mark_output(network.add_activation(x, trt.ActivationType.RELU).get_output(0))
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    if plan is None:
        raise RuntimeError("build_serialized_network returned None")
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("deserialize_cuda_engine returned None")
    return engine.num_io_tensors


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: tensorrt_smoke.py <expected tensorrt version>", file=sys.stderr)
        return 2
    expected = argv[0]
    if not hasattr(sys, "_is_gil_enabled"):
        print("not a free-threaded-capable interpreter (3.13+)", file=sys.stderr)
        return 1

    import tensorrt as trt

    print("tensorrt", trt.__version__, "from", trt.__file__)
    print("GIL enabled after import:", sys._is_gil_enabled())
    if trt.__version__ != expected:
        print(f"expected tensorrt {expected}, got {trt.__version__}", file=sys.stderr)
        return 1
    nvinfer = loaded_library(NVINFER)
    print(NVINFER, "loaded from", nvinfer)
    if nvinfer is None or "tensorrt_libs" not in nvinfer:
        print(f"{NVINFER} must come from the tensorrt-cu13-libs wheel (tensorrt_libs/)", file=sys.stderr)
        return 1

    devices = cuda_device_count()
    if not devices:
        print("no CUDA device visible: Builder and engine build skipped")
        return 0
    print(f"{devices} CUDA device(s): tiny engine built, {build_tiny_engine(trt)} I/O tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
