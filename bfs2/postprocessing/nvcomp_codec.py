"""Experimental nvCOMP-backed codecs for Zarr v2 compatibility."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import numcodecs
import numpy as np

logger = logging.getLogger(__name__)

HAVE_NVCOMP = True
try:
    import nvidia.nvcomp as nvcomp
except ImportError:  # pragma: no cover - optional dependency
    HAVE_NVCOMP = False
    nvcomp = None

_CODEC_CACHE: dict[tuple[int | None, int], Any] = {}
_CODEC_CACHE_LOCK = threading.Lock()


def _as_uint8_view(buf: Any) -> np.ndarray:
    """Return a flat contiguous uint8 view over the source buffer."""
    if isinstance(buf, np.ndarray):
        arr = np.ascontiguousarray(buf)
        return arr.view(np.uint8).reshape(-1)
    return np.frombuffer(bytes(buf), dtype=np.uint8)


class NvcompZstdCompat(numcodecs.Zstd):
    """Encode standard zstd frames with nvCOMP while decoding with numcodecs."""

    def __init__(
        self,
        level: int = 1,
        device_id: int | None = None,
        uncomp_chunk_size: int = 65536,
    ) -> None:
        super().__init__(level=int(level))
        self.device_id = device_id
        self.uncomp_chunk_size = int(uncomp_chunk_size)

    def _resolved_device_id(self) -> int | None:
        if self.device_id is not None:
            return self.device_id
        env_value = os.environ.get("BFS2_NVCOMP_DEVICE_ID", "").strip()
        if not env_value:
            return None
        try:
            return int(env_value)
        except ValueError:
            return None

    def _codec(self):
        device_id = self._resolved_device_id()
        cache_key = (device_id, self.uncomp_chunk_size)
        with _CODEC_CACHE_LOCK:
            codec = _CODEC_CACHE.get(cache_key)
            if codec is None:
                codec = nvcomp.Codec(
                    algorithm="Zstd",
                    device_id=device_id,
                    uncomp_chunk_size=self.uncomp_chunk_size,
                    bitstream_kind=nvcomp.BitstreamKind.RAW,
                )
                _CODEC_CACHE[cache_key] = codec
        return codec

    def encode(self, buf: Any) -> bytes:
        if not HAVE_NVCOMP:
            raise RuntimeError(
                "nvCOMP compression requested but nvidia-nvcomp is not installed"
            )

        src = _as_uint8_view(buf)
        encoded = self._codec().encode(nvcomp.as_array(src))
        return bytes(encoded.cpu())
