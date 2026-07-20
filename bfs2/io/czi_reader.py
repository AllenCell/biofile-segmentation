"""
High-performance CZI file reader with parallel Z-slice reading.

Uses pylibczirw directly (not through BioImage) for frame-level parallelism,
matching the RemoteND2Reader pattern. Each Z-slice is read independently via
GetSingleChannelScalingTileAccessorData, enabling ThreadPoolExecutor-based
parallel reads that saturate network and disk I/O.
"""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree

import _pylibCZIrw
import numpy as np

logger = logging.getLogger(__name__)

# Module-level metadata cache (keyed by file path)
_czi_metadata_cache: dict[str, dict] = {}
_cache_lock = threading.Lock()

# Total subblock-cache budget (MB) across all per-thread reader instances of
# one CZIReader. Parallel reads previously opened max_workers+1 readers, each
# holding a ~cache_size_mb subblock cache (code-review finding I10). Workers
# are capped so pooled readers never hold more than this budget in caches;
# with the default cache_size_mb=64 this preserves the default 8 workers.
_CZI_READER_CACHE_BUDGET_MB = 512

# PixelType -> numpy dtype mapping
_PIXEL_TYPE_TO_DTYPE: dict[_pylibCZIrw.PixelType, np.dtype] = {
    _pylibCZIrw.PixelType.Gray8: np.dtype("uint8"),
    _pylibCZIrw.PixelType.Gray16: np.dtype("uint16"),
    _pylibCZIrw.PixelType.Gray32: np.dtype("uint32"),
    _pylibCZIrw.PixelType.Gray32Float: np.dtype("float32"),
}

# Reusable no-tint color (all white = no color change)
_NO_TINT = _pylibCZIrw.RgbFloatColor()
_NO_TINT.r = 1.0
_NO_TINT.g = 1.0
_NO_TINT.b = 1.0


def _make_roi(x: int, y: int, w: int, h: int) -> _pylibCZIrw.IntRect:
    roi = _pylibCZIrw.IntRect()
    roi.x = x
    roi.y = y
    roi.w = w
    roi.h = h
    return roi


def _to_intrect(obj: object) -> _pylibCZIrw.IntRect:
    """Extract IntRect from an object that may be IntRect or BoundingBoxes."""
    if isinstance(obj, _pylibCZIrw.IntRect):
        return obj
    # BoundingBoxes wraps IntRect in .boundingBoxLayer0 or .boundingBox
    if hasattr(obj, "boundingBoxLayer0"):
        return obj.boundingBoxLayer0
    if hasattr(obj, "boundingBox"):
        return obj.boundingBox
    raise TypeError(f"Cannot extract IntRect from {type(obj)}: {obj}")


def clear_czi_metadata_cache() -> None:
    with _cache_lock:
        _czi_metadata_cache.clear()


def _parse_czi_pixel_sizes(xml_str: str) -> tuple[float | None, float | None, float | None]:
    """Parse (x, y, z) physical pixel sizes in micrometers from CZI XML metadata.

    Zeiss CZI files can encode anisotropic XY sampling, so X and Y are parsed
    independently. If the Y distance is absent, it falls back to X so callers
    still receive a usable isotropic-XY value. Returns ``None`` for any axis
    that cannot be parsed.
    """
    pixel_x: float | None = None
    pixel_y: float | None = None
    pixel_z: float | None = None

    root = ElementTree.fromstring(xml_str)
    ns = {"m": "http://www.zeiss.com/2019/01/01"}
    # Try standard Zeiss path
    scaling = root.find(".//m:Scaling/m:Items", ns)
    if scaling is None:
        # Fallback: try without namespace
        scaling = root.find(".//Scaling/Items")
    if scaling is not None:
        for dist in scaling.findall("m:Distance", ns) or scaling.findall("Distance"):
            axis_id = dist.get("Id", "")
            val_el = dist.find("m:Value", ns)
            if val_el is None:
                val_el = dist.find("Value")
            if val_el is not None and val_el.text:
                val_um = float(val_el.text) * 1e6  # meters -> micrometers
                if axis_id == "X":
                    pixel_x = val_um
                elif axis_id == "Y":
                    pixel_y = val_um
                elif axis_id == "Z":
                    pixel_z = val_um

    # If Y was not present in the metadata, fall back to X so callers still
    # get a usable isotropic-XY value rather than None.
    if pixel_y is None:
        pixel_y = pixel_x

    return pixel_x, pixel_y, pixel_z


class CZIReader:
    """High-performance CZI reader with parallel Z-slice reading.

    Opens a CZI file using pylibczirw directly and provides parallel
    Z-stack reading via ThreadPoolExecutor. Each worker thread opens
    its own reader instance for thread safety.

    Parameters
    ----------
    path : str
        Path to the CZI file (local path or URL supported by pylibczirw).
    cache_size_mb : int
        Max subblock cache size per reader instance in MB.
    """

    def __init__(self, path: str, cache_size_mb: int = 64):
        self.path = path
        self._cache_size_mb = cache_size_mb

        # Free-list of per-thread readers reused across read_zstack* calls
        # instead of opening (and re-opening) one reader per worker per call,
        # each with its own ~cache_size_mb subblock cache (I10).
        self._pool_readers: list[_pylibCZIrw.czi_reader] = []
        self._pool_lock = threading.Lock()

        # Open primary reader for metadata
        self._reader = self._open_reader()

        # Parse metadata (cached at module level)
        self._load_metadata()

    def _open_reader(self) -> _pylibCZIrw.czi_reader:
        cache_opts = _pylibCZIrw.SubBlockCacheOptions()
        cache_opts.cacheType = _pylibCZIrw.CacheType.Standard
        cache_opts.pruneOptions.maxMemoryUsage = self._cache_size_mb * 1024 * 1024
        cache_opts.pruneOptions.maxSubBlockCount = 500
        return _pylibCZIrw.czi_reader(self.path, cache_opts)

    def _max_parallel_workers(self, max_workers: int) -> int:
        """Cap workers so pooled reader subblock caches stay within budget (I10)."""
        budget_workers = max(1, _CZI_READER_CACHE_BUDGET_MB // max(1, self._cache_size_mb))
        return max(1, min(max_workers, budget_workers))

    def _acquire_pooled_reader(self) -> _pylibCZIrw.czi_reader:
        """Take a reader from the free-list, opening a new one only when empty."""
        with self._pool_lock:
            if self._pool_readers:
                return self._pool_readers.pop()
        return self._open_reader()

    def _release_pooled_reader(self, reader: _pylibCZIrw.czi_reader) -> None:
        """Return a reader to the free-list for reuse by later reads."""
        with self._pool_lock:
            self._pool_readers.append(reader)

    def _load_metadata(self) -> None:
        with _cache_lock:
            cached = _czi_metadata_cache.get(self.path)

        if cached:
            self._apply_cached_metadata(cached)
            logger.info(f"[CZI_CACHE HIT] Using cached metadata for {self.path}")
            return

        r = self._reader  # Always set when called from __init__
        assert r is not None
        DI = _pylibCZIrw.DimensionIndex

        self.num_scenes = max(1, r.GetDimensionSize(DI.S))
        self.num_channels = max(1, r.GetDimensionSize(DI.C))
        self.num_timepoints = max(1, r.GetDimensionSize(DI.T))
        self.num_z = max(1, r.GetDimensionSize(DI.Z))

        # Get pixel type and dtype
        self.pixel_type = r.GetChannelPixelType(0)
        self.dtype = _PIXEL_TYPE_TO_DTYPE.get(self.pixel_type, np.dtype("uint16"))

        # Get image dimensions from subblock statistics
        stats = r.GetSubBlockStats()
        bbox = _to_intrect(stats.boundingBoxLayer0Only)
        self.width = bbox.w
        self.height = bbox.h
        self._bbox_x = bbox.x
        self._bbox_y = bbox.y

        # Per-scene bounding boxes (for multi-position files)
        self._scene_bboxes: dict[int, tuple[int, int, int, int]] = {}
        if stats.sceneBoundingBoxes:
            for scene_idx, sb_raw in stats.sceneBoundingBoxes.items():
                sb = _to_intrect(sb_raw)
                self._scene_bboxes[scene_idx] = (sb.x, sb.y, sb.w, sb.h)

        # Parse XML metadata for pixel sizes.
        # pixel_size_xy holds the X sampling (kept for backward compatibility);
        # pixel_size_y is parsed independently because Zeiss CZI files can have
        # anisotropic XY sampling — reusing X for Y silently corrupts it.
        self.pixel_size_xy = None
        self.pixel_size_y = None
        self.pixel_size_z = None
        try:
            xml_str = r.GetXmlMetadata()
            self.pixel_size_xy, self.pixel_size_y, self.pixel_size_z = _parse_czi_pixel_sizes(xml_str)
        except Exception as e:
            logger.debug(f"Could not parse CZI XML metadata for pixel sizes: {e}")

        # Cache metadata
        meta = {
            "num_scenes": self.num_scenes,
            "num_channels": self.num_channels,
            "num_timepoints": self.num_timepoints,
            "num_z": self.num_z,
            "pixel_type": self.pixel_type,
            "dtype": self.dtype,
            "width": self.width,
            "height": self.height,
            "bbox_x": self._bbox_x,
            "bbox_y": self._bbox_y,
            "scene_bboxes": self._scene_bboxes,
            "pixel_size_xy": self.pixel_size_xy,
            "pixel_size_y": self.pixel_size_y,
            "pixel_size_z": self.pixel_size_z,
        }
        with _cache_lock:
            _czi_metadata_cache[self.path] = meta

        logger.info(
            f"[CZI] Opened {self.path}: {self.num_scenes}S, {self.num_channels}C, "
            f"{self.num_timepoints}T, {self.num_z}Z, {self.height}x{self.width}, "
            f"dtype={self.dtype}, pixel_x={self.pixel_size_xy}, pixel_y={self.pixel_size_y}, "
            f"pixel_z={self.pixel_size_z}"
        )

    def _apply_cached_metadata(self, cached: dict) -> None:
        self.num_scenes = cached["num_scenes"]
        self.num_channels = cached["num_channels"]
        self.num_timepoints = cached["num_timepoints"]
        self.num_z = cached["num_z"]
        self.pixel_type = cached["pixel_type"]
        self.dtype = cached["dtype"]
        self.width = cached["width"]
        self.height = cached["height"]
        self._bbox_x = cached["bbox_x"]
        self._bbox_y = cached["bbox_y"]
        self._scene_bboxes = cached["scene_bboxes"]
        self.pixel_size_xy = cached["pixel_size_xy"]
        self.pixel_size_y = cached.get("pixel_size_y", cached["pixel_size_xy"])
        self.pixel_size_z = cached["pixel_size_z"]

    def _get_scene_roi(self, s: int, crop: tuple[int, int, int, int, int, int] | None = None) -> _pylibCZIrw.IntRect:
        """Get the ROI for a scene, optionally with crop applied.

        Parameters
        ----------
        s : int
            Scene index.
        crop : tuple, optional
            (z_start, z_end, y_start, y_end, x_start, x_end) - Y/X applied to ROI.

        Returns
        -------
        IntRect
            ROI for the GetSingleChannelScalingTileAccessorData call.
        """
        if s in self._scene_bboxes:
            bx, by, bw, bh = self._scene_bboxes[s]
        else:
            bx, by, bw, bh = self._bbox_x, self._bbox_y, self.width, self.height

        if crop is not None:
            _, _, y_start, y_end, x_start, x_end = crop
            return _make_roi(bx + x_start, by + y_start, x_end - x_start, y_end - y_start)
        return _make_roi(bx, by, bw, bh)

    def _read_frame(
        self,
        reader: _pylibCZIrw.czi_reader,
        t: int,
        c: int,
        z: int,
        s: int,
        roi: _pylibCZIrw.IntRect,
    ) -> np.ndarray:
        """Read a single 2D frame (one Z-slice) using an existing reader."""
        # plane_spec: space-separated "C0 Z5 T10" (pylibczirw convention)
        # scene_spec: just the number as string, or "" if single-scene
        plane_spec = f"C{c} Z{z} T{t}"
        scene_spec = str(s) if self.num_scenes > 1 else ""

        pimage = reader.GetSingleChannelScalingTileAccessorData(
            self.pixel_type,
            roi,
            _NO_TINT,
            1.0,
            plane_spec,
            scene_spec,
        )
        # pylibczirw PImage exposes a non-C-contiguous memoryview that
        # np.frombuffer rejects.  np.array() handles any array/buffer protocol
        # object and always produces an owned, contiguous copy.
        frame = np.array(pimage, dtype=self.dtype, copy=True).reshape(roi.h, roi.w)
        return frame

    def read_zstack(
        self,
        t: int,
        c: int,
        s: int = 0,
        max_workers: int = 8,
        crop: tuple[int, int, int, int, int, int] | None = None,
    ) -> np.ndarray:
        """Read a full Z-stack with parallel Z-slice reading.

        Parameters
        ----------
        t : int
            Timepoint index (0-based).
        c : int
            Channel index (0-based).
        s : int
            Scene index (0-based).
        max_workers : int
            Number of threads for parallel Z-slice reads.
        crop : tuple, optional
            (z_start, z_end, y_start, y_end, x_start, x_end) for 3D crop.
            Z range selects which slices to read; Y/X crop is applied via ROI.

        Returns
        -------
        np.ndarray
            Z-stack with shape (Z, Y, X).
        """
        roi = self._get_scene_roi(s, crop)
        out_h, out_w = roi.h, roi.w

        # Determine Z range
        if crop is not None:
            z_start, z_end = crop[0], crop[1]
        else:
            z_start, z_end = 0, self.num_z

        num_z_out = z_end - z_start
        z_indices = list(range(z_start, z_end))

        # Pre-allocate output array
        output = np.empty((num_z_out, out_h, out_w), dtype=self.dtype)

        if max_workers <= 1 or num_z_out <= 1:
            # Sequential path
            for i, z in enumerate(z_indices):
                output[i] = self._read_frame(self._reader, t, c, z, s, roi)
        else:
            # Parallel path: workers borrow readers from the instance pool so
            # at most `workers` extra readers (and subblock caches) ever exist
            # and they are reused across calls instead of reopened (I10).
            def _read_z_slice(args: tuple[int, int]) -> None:
                out_idx, z = args
                reader = self._acquire_pooled_reader()
                try:
                    output[out_idx] = self._read_frame(reader, t, c, z, s, roi)
                finally:
                    self._release_pooled_reader(reader)

            workers = min(self._max_parallel_workers(max_workers), num_z_out)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="czi_z") as pool:
                list(pool.map(_read_z_slice, enumerate(z_indices)))

        return output

    def read_zstack_multichannel(
        self,
        t: int,
        channels: list[int],
        s: int = 0,
        max_workers: int = 8,
        crop: tuple[int, int, int, int, int, int] | None = None,
    ) -> dict[int, np.ndarray]:
        """Read Z-stacks for multiple channels in parallel.

        Unlike ND2's interleaved format, CZI stores channels separately so
        there's no single-pass multi-channel optimization. But we can still
        read all (channel, z) combinations in parallel for throughput.

        Returns
        -------
        dict[int, np.ndarray]
            Mapping of channel index to Z-stack (Z, Y, X).
        """
        roi = self._get_scene_roi(s, crop)
        out_h, out_w = roi.h, roi.w

        if crop is not None:
            z_start, z_end = crop[0], crop[1]
        else:
            z_start, z_end = 0, self.num_z

        num_z_out = z_end - z_start
        z_indices = list(range(z_start, z_end))

        # Pre-allocate output arrays for all channels
        outputs: dict[int, np.ndarray] = {}
        for ch in channels:
            outputs[ch] = np.empty((num_z_out, out_h, out_w), dtype=self.dtype)

        # Build all (channel, z_index, z_slice) tasks
        tasks: list[tuple[int, int, int]] = []
        for ch in channels:
            for i, z in enumerate(z_indices):
                tasks.append((ch, i, z))

        if max_workers <= 1 or len(tasks) <= 1:
            for ch, out_idx, z in tasks:
                outputs[ch][out_idx] = self._read_frame(self._reader, t, ch, z, s, roi)
        else:
            # Workers borrow readers from the shared instance pool (I10).
            def _read_slice(args: tuple[int, int, int]) -> None:
                ch, out_idx, z = args
                reader = self._acquire_pooled_reader()
                try:
                    outputs[ch][out_idx] = self._read_frame(reader, t, ch, z, s, roi)
                finally:
                    self._release_pooled_reader(reader)

            workers = min(self._max_parallel_workers(max_workers), len(tasks))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="czi_mc") as pool:
                list(pool.map(_read_slice, tasks))

        return outputs

    def close(self) -> None:
        # Close pooled per-thread readers first (I10).
        with self._pool_lock:
            pooled, self._pool_readers = self._pool_readers, []
        for _r in pooled:
            try:
                _r.close()
            except Exception:
                pass
        if self._reader is not None:
            try:
                self._reader.close()
            except Exception:
                pass
            self._reader = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def __del__(self):
        self.close()
