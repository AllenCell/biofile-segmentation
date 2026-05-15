"""
ND2 Remote/Streaming Reader using fsspec

This module provides streaming access to ND2 files via fsspec, enabling:
- HTTP/HTTPS byte-range requests for remote files
- S3/GCS/Azure cloud storage access
- Local file access with optimized parallel I/O

Key features:
- Only downloads the frames you request (no full file download)
- Metadata extraction downloads ~KB of data
- Thread-safe: create one reader per thread for parallel access
- Parallel Z-stack reading with configurable thread count

This implementation is designed for integration into the nd2 package:
https://github.com/tlambert03/nd2

Usage:
    from nd2_fsspec_reader import ND2FsspecReader

    # Remote file (S3, HTTP, etc.)
    with ND2FsspecReader("https://example.com/file.nd2") as reader:
        print(f"Shape: {reader.shape}")  # (T, C, Z, Y, X)
        zstack = reader.read_zstack(t=0, c=0)  # (Z, Y, X) array

    # Local file with optimized parallel I/O
    with ND2FsspecReader("/path/to/file.nd2") as reader:
        zstack = reader.read_zstack(t=0, c=0, max_workers=8)

Author: Derek Lai / BFS Team
License: BSD-3-Clause (same as nd2 package)
"""

from __future__ import annotations

import logging
import re
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import DTypeLike

logger = logging.getLogger(__name__)


class _NamedFileWrapper:
    """Wrapper to add 'name' attribute to file-like objects.

    The nd2 library's get_version() requires file objects to have a 'name'
    attribute for error messages.
    """

    def __init__(self, file_obj: BinaryIO, name: str) -> None:
        self._file = file_obj
        self.name = name

    def read(self, size: int = -1) -> bytes:
        return self._file.read(size)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._file.seek(offset, whence)

    def tell(self) -> int:
        return self._file.tell()

    def close(self) -> None:
        self._file.close()


class ND2FsspecReader:
    """Read ND2 files via fsspec for streaming/remote access.

    This reader enables streaming access to large ND2 files (1TB+) without
    downloading the entire file. It uses nd2's low-level parsing functions
    that only require seek() and read() operations.

    Supports:
    - HTTP/HTTPS URLs with byte-range requests
    - S3 paths (s3://bucket/key.nd2) via s3fs
    - GCS paths (gs://bucket/key.nd2) via gcsfs
    - Local and network paths (for benchmarking/comparison)

    Attributes:
        shape: Tuple of (T, C, Z, Y, X) dimensions
        dims: Dict mapping dimension names to sizes
        channels: List of channel names
        dtype: NumPy dtype of the data
    """

    def __init__(
        self,
        path: str,
        *,
        block_size: int = 8 * 1024 * 1024,
        validate_frames: bool = False,
    ) -> None:
        """Initialize ND2 reader for local or remote files.

        Args:
            path: File path or URL. Supports:
                - Local paths: /path/to/file.nd2
                - Network paths: //server/share/file.nd2
                - HTTP/HTTPS: https://example.com/file.nd2
                - S3: s3://bucket/key.nd2
            block_size: fsspec block size for remote reads (default 8MB)
            validate_frames: If True, verify frame data integrity on init
        """
        self._path = path
        self._block_size = block_size

        # Detect path type
        self._is_remote = any(
            path.startswith(prefix)
            for prefix in ('http://', 'https://', 's3://', 'gs://', 'az://')
        )

        # Internal state
        self._file: Any = None
        self._chunkmap: dict[bytes, tuple[int, int]] = {}
        self._version: tuple[int, int] = (0, 0)
        self._closed = False

        # Dimensions (populated during init)
        self.width: int = 0
        self.height: int = 0
        self.num_z: int = 1
        self.num_channels: int = 1
        self.num_timepoints: int = 1
        self.num_scenes: int = 1
        self.dtype: np.dtype = np.dtype(np.uint16)
        self.bits_per_component: int = 16
        self.component_count: int = 1
        self.sequence_count: int = 0
        self.channels: list[str] = []

        # Channel handling
        self._channels_interleaved: bool = False
        self._channel_to_component: list[int] = []

        # Loop order for frame indexing
        self._loop_order: list[str] = []
        self._loop_counts: dict[str, int] = {}

        # Initialize
        self._initialize()

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        """Return (T, C, Z, Y, X) shape tuple."""
        return (
            self.num_timepoints,
            self.num_channels,
            self.num_z,
            self.height,
            self.width,
        )

    @property
    def dims(self) -> dict[str, int]:
        """Return dimension sizes as a dict."""
        return {
            'T': self.num_timepoints,
            'C': self.num_channels,
            'Z': self.num_z,
            'Y': self.height,
            'X': self.width,
            'S': self.num_scenes,
        }

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return 5

    @property
    def closed(self) -> bool:
        """Whether the file is closed."""
        return self._closed

    def __enter__(self) -> "ND2FsspecReader":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the file handle."""
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None
        self._closed = True

    def _initialize(self) -> None:
        """Parse chunkmap and metadata from file."""
        import fsspec

        # Import nd2 parsing functions
        from nd2._parse._chunk_decode import get_chunkmap, get_version

        # Open file
        if self._is_remote:
            logger.debug(f"Opening remote ND2: {self._path}")
            f = fsspec.open(
                self._path, mode='rb', block_size=self._block_size
            ).open()
        else:
            logger.debug(f"Opening local ND2: {self._path}")
            f = open(self._path, 'rb')

        self._file = _NamedFileWrapper(f, self._path)

        # Get version and chunkmap
        self._version = get_version(self._file)
        self._chunkmap = get_chunkmap(self._file)

        logger.debug(f"ND2 version: {self._version}, chunks: {len(self._chunkmap)}")

        # Parse metadata
        self._parse_metadata()
        self._parse_experiment_loops()

        # Determine channel interleaving
        self._channels_interleaved = (
            self.component_count > 1 and
            self.component_count == self.num_channels
        )

        logger.info(
            f"ND2FsspecReader: {self.num_timepoints}T x {self.num_scenes}S x "
            f"{self.num_channels}C x {self.num_z}Z x {self.height}Y x {self.width}X"
        )

    def _parse_metadata(self) -> None:
        """Extract dimensions and channel info from metadata chunks."""
        from nd2._parse._chunk_decode import read_nd2_chunk
        from nd2._parse._clx_lite import json_from_clx_lite_variant
        from nd2._parse._clx_xml import json_from_clx_variant

        def decode_chunk(data: bytes) -> dict:
            if data.startswith(b"<"):
                return json_from_clx_variant(data, strip_prefix=False)
            return json_from_clx_lite_variant(data, strip_prefix=False)

        # Parse ImageAttributesLV! for dimensions
        if b'ImageAttributesLV!' in self._chunkmap:
            offset, _ = self._chunkmap[b'ImageAttributesLV!']
            attr_data = read_nd2_chunk(self._file, offset)
            try:
                raw = decode_chunk(attr_data)
                raw = raw.get('SLxImageAttributes', raw)

                self.width = raw.get('uiWidth', 0)
                self.height = raw.get('uiHeight', 0)
                self.bits_per_component = raw.get('uiBpcSignificant', 16)
                self.component_count = raw.get('uiComp', 1)
                self.sequence_count = raw.get('uiSequenceCount', 0)

                # Determine dtype
                if self.bits_per_component <= 8:
                    self.dtype = np.dtype(np.uint8)
                elif self.bits_per_component <= 16:
                    self.dtype = np.dtype(np.uint16)
                else:
                    self.dtype = np.dtype(np.float32)
            except Exception as e:
                logger.warning(f"Failed to parse ImageAttributesLV!: {e}")

        # Parse ImageMetadataSeqLV|0! for channel info
        if b'ImageMetadataSeqLV|0!' in self._chunkmap:
            offset, _ = self._chunkmap[b'ImageMetadataSeqLV|0!']
            meta_data = read_nd2_chunk(self._file, offset)
            try:
                raw = decode_chunk(meta_data)
                raw = raw.get('SLxPictureMetadata', raw)

                planes = raw.get('sPicturePlanes', {})
                plane_list = planes.get('sPlaneNew', planes.get('sPlane', {}))

                if isinstance(plane_list, dict):
                    self.channels = []
                    self._channel_to_component = []

                    for key in sorted(plane_list.keys()):
                        plane = plane_list[key]
                        name = plane.get('sDescription', f'Channel {key}')
                        self.channels.append(name)

                        # Extract component index from key
                        match = re.search(r'(\d+)$', key)
                        comp_idx = int(match.group(1)) if match else len(self.channels) - 1
                        self._channel_to_component.append(comp_idx)

                    self.num_channels = len(self.channels)
            except Exception as e:
                logger.warning(f"Failed to parse ImageMetadataSeqLV|0!: {e}")

    def _parse_experiment_loops(self) -> None:
        """Parse experiment loops for T, Z, scene dimensions."""
        from nd2._parse._chunk_decode import read_nd2_chunk
        from nd2._parse._clx_lite import json_from_clx_lite_variant
        from nd2._parse._clx_xml import json_from_clx_variant

        def decode_chunk(data: bytes) -> dict:
            if data.startswith(b"<"):
                return json_from_clx_variant(data, strip_prefix=False)
            return json_from_clx_lite_variant(data, strip_prefix=False)

        # Try position arrays for Z and scenes
        z_from_pos, scenes_from_pos = self._parse_position_arrays()
        if z_from_pos:
            self.num_z = int(z_from_pos)
        if scenes_from_pos:
            self.num_scenes = int(scenes_from_pos)

        # Fallback to ImageMetadataLV!
        if b'ImageMetadataLV!' in self._chunkmap:
            offset, _ = self._chunkmap[b'ImageMetadataLV!']
            exp_data = read_nd2_chunk(self._file, offset)

            try:
                raw = decode_chunk(exp_data)
                exp = raw.get('SLxExperiment', raw)

                if isinstance(exp, dict):
                    loops = exp.get('uLoopPars', {})

                    if isinstance(loops, dict):
                        for loop_key in sorted(loops.keys()):
                            loop = loops[loop_key]
                            if not isinstance(loop, dict):
                                continue

                            loop_type = str(loop.get('Type', ''))
                            count = int(loop.get('uiCount', 1))

                            if 'ZStackLoop' in loop_type or 'ZSeries' in loop_type:
                                if self.num_z == 1:
                                    self.num_z = count
                            elif 'TimeLoop' in loop_type or 'NETimeLoop' in loop_type:
                                if self.num_timepoints == 1:
                                    self.num_timepoints = count
                            elif 'XYPosLoop' in loop_type:
                                if self.num_scenes == 1:
                                    self.num_scenes = count
            except Exception as e:
                logger.warning(f"Failed to parse ImageMetadataLV!: {e}")

        # Infer missing dimensions from sequence count
        if self.sequence_count > 0:
            expected = self.num_timepoints * self.num_z * self.num_scenes
            if expected != self.sequence_count:
                if self.num_z == 1:
                    possible_z = self.sequence_count // (self.num_timepoints * self.num_scenes)
                    if possible_z > 1:
                        self.num_z = possible_z

    def _parse_position_arrays(self) -> tuple[int | None, int | None]:
        """Parse CustomData|X/Y! arrays for scene detection."""
        from nd2._parse._chunk_decode import read_nd2_chunk

        x_key = b'CustomData|X!'
        y_key = b'CustomData|Y!'

        if x_key not in self._chunkmap or y_key not in self._chunkmap:
            return None, None

        try:
            offset, _ = self._chunkmap[x_key]
            x_data = read_nd2_chunk(self._file, offset)
            x_arr = np.frombuffer(x_data, dtype=np.float64)

            offset, _ = self._chunkmap[y_key]
            y_data = read_nd2_chunk(self._file, offset)
            y_arr = np.frombuffer(y_data, dtype=np.float64)

            if len(x_arr) == 0:
                return None, None

            # Cluster positions to find scenes
            xy_rounded = [
                (round(x / 100) * 100, round(y / 100) * 100)
                for x, y in zip(x_arr, y_arr)
            ]

            seen = set()
            unique_positions = []
            for xy in xy_rounded:
                if xy not in seen:
                    seen.add(xy)
                    unique_positions.append(xy)

            num_scenes = len(unique_positions)

            # Find Z by detecting position transitions
            scene_idx = [unique_positions.index(xy) for xy in xy_rounded]
            transitions = np.where(np.diff(scene_idx) != 0)[0] + 1
            num_z = transitions[0] if len(transitions) > 0 else None

            return num_z, num_scenes

        except Exception as e:
            logger.debug(f"Failed to parse position arrays: {e}")
            return None, None

    def _get_frame_index(self, t: int, c: int, z: int, s: int = 0) -> int:
        """Calculate linear frame index from coordinates."""
        num_z = max(1, self.num_z)
        num_s = max(1, self.num_scenes)
        num_c = max(1, self.num_channels)

        if self._channels_interleaved:
            # Channels in each frame as components
            frames_per_scene = num_z
            frames_per_timepoint = num_s * frames_per_scene
            return t * frames_per_timepoint + s * frames_per_scene + z
        else:
            # Channels as separate frames
            frames_per_channel = num_z
            frames_per_scene = num_c * frames_per_channel
            frames_per_timepoint = num_s * frames_per_scene
            return (
                t * frames_per_timepoint +
                s * frames_per_scene +
                c * frames_per_channel +
                z
            )

    def _decode_frame(self, raw_bytes: bytes) -> np.ndarray:
        """Decode raw chunk bytes to numpy array."""
        # Skip 8-byte frame header
        if len(raw_bytes) > 8:
            raw_bytes = raw_bytes[8:]

        # Check compression
        if len(raw_bytes) >= 4:
            # LZ4 magic
            if raw_bytes[:4] == b'\x04\x22\x4D\x18':
                try:
                    import lz4.frame
                    raw_bytes = lz4.frame.decompress(raw_bytes)
                except ImportError:
                    raise ImportError("LZ4 detected but lz4 not installed")
            # zlib magic
            elif raw_bytes[0] == 0x78:
                try:
                    raw_bytes = zlib.decompress(raw_bytes)
                except zlib.error:
                    pass  # Not actually compressed

        # Calculate expected size
        pixels = self.height * self.width * self.component_count
        expected = pixels * self.dtype.itemsize

        if len(raw_bytes) < expected:
            raise ValueError(f"Frame too small: {len(raw_bytes)} < {expected}")

        frame = np.frombuffer(raw_bytes[:expected], dtype=self.dtype)

        if self.component_count > 1:
            return frame.reshape((self.height, self.width, self.component_count))
        return frame.reshape((self.height, self.width))

    def read_frame(
        self, t: int = 0, c: int = 0, z: int = 0, s: int = 0
    ) -> np.ndarray:
        """Read a single 2D frame.

        Args:
            t: Timepoint index (0-based)
            c: Channel index (0-based)
            z: Z-slice index (0-based)
            s: Scene index (0-based)

        Returns:
            2D numpy array of shape (Y, X)
        """
        from nd2._parse._chunk_decode import read_nd2_chunk

        frame_idx = self._get_frame_index(t, c, z, s)
        chunk_key = f'ImageDataSeq|{frame_idx}!'.encode()

        if chunk_key not in self._chunkmap:
            raise KeyError(f"Frame not found: t={t}, c={c}, z={z}, s={s}")

        offset, _ = self._chunkmap[chunk_key]
        raw_bytes = read_nd2_chunk(self._file, offset)
        frame = self._decode_frame(raw_bytes)

        # Extract channel if interleaved
        if self._channels_interleaved and frame.ndim == 3:
            comp_idx = self._channel_to_component[c] if c < len(self._channel_to_component) else c
            frame = frame[:, :, comp_idx]

        return frame

    def read_zstack(
        self,
        t: int = 0,
        c: int = 0,
        s: int = 0,
        max_workers: int = 8,
    ) -> np.ndarray:
        """Read a complete Z-stack with parallel I/O.

        This is the primary method for efficient data extraction.
        Uses parallel reads to maximize throughput.

        Args:
            t: Timepoint index (0-based)
            c: Channel index (0-based)
            s: Scene index (0-based)
            max_workers: Number of parallel threads (default: 8)

        Returns:
            3D numpy array of shape (Z, Y, X)
        """
        if self._is_remote:
            return self._read_zstack_remote(t, c, s, max_workers)
        return self._read_zstack_local(t, c, s, max_workers)

    def _read_zstack_local(
        self, t: int, c: int, s: int, max_workers: int
    ) -> np.ndarray:
        """Read Z-stack from local file with parallel reads."""
        thread_local = threading.local()

        # Calculate chunk info
        chunk_info = []
        for z in range(self.num_z):
            frame_idx = self._get_frame_index(t, c, z, s)
            chunk_key = f'ImageDataSeq|{frame_idx}!'.encode()
            if chunk_key not in self._chunkmap:
                raise KeyError(f"Frame not found: t={t}, c={c}, z={z}, s={s}")
            offset, _ = self._chunkmap[chunk_key]
            chunk_info.append((z, offset))

        # Estimate chunk size
        frame_bytes = self.height * self.width * self.dtype.itemsize
        if self._channels_interleaved:
            frame_bytes *= self.component_count
        chunk_size = 16 + 8192 + frame_bytes + 1024

        def get_file():
            if not hasattr(thread_local, 'file'):
                thread_local.file = open(self._path, 'rb')
            return thread_local.file

        def read_chunk(z_offset: tuple[int, int]) -> tuple[int, np.ndarray]:
            z_idx, offset = z_offset
            f = get_file()
            f.seek(offset)
            chunk_bytes = f.read(chunk_size)

            # Parse ND2 chunk header
            signature = struct.unpack('<I', chunk_bytes[0:4])[0]
            if signature != 0x0ABECEDA:
                raise ValueError(f"Invalid signature at Z={z_idx}")

            name_len = struct.unpack('<I', chunk_bytes[4:8])[0]
            data_len = struct.unpack('<Q', chunk_bytes[8:16])[0]
            data_start = 16 + name_len
            raw = chunk_bytes[data_start:data_start + data_len]

            frame = self._decode_frame(raw)

            if self._channels_interleaved and frame.ndim == 3:
                comp = self._channel_to_component[c] if c < len(self._channel_to_component) else c
                frame = frame[:, :, comp]

            return (z_idx, frame)

        # Parallel read
        output = np.empty((self.num_z, self.height, self.width), dtype=self.dtype)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(read_chunk, ci): ci[0] for ci in chunk_info}
            for future in as_completed(futures):
                z_idx, frame = future.result()
                output[z_idx] = frame

        return output

    def _read_zstack_remote(
        self, t: int, c: int, s: int, max_workers: int
    ) -> np.ndarray:
        """Read Z-stack from remote URL with parallel HTTP requests."""
        import requests

        # Calculate chunk info
        chunk_info = []
        for z in range(self.num_z):
            frame_idx = self._get_frame_index(t, c, z, s)
            chunk_key = f'ImageDataSeq|{frame_idx}!'.encode()
            if chunk_key not in self._chunkmap:
                raise KeyError(f"Frame not found: t={t}, c={c}, z={z}, s={s}")
            offset, _ = self._chunkmap[chunk_key]
            chunk_info.append((z, offset))

        # Estimate chunk size
        frame_bytes = self.height * self.width * self.dtype.itemsize
        if self._channels_interleaved:
            frame_bytes *= self.component_count
        chunk_size = 16 + 8192 + frame_bytes + 1024

        # Use session for connection pooling
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=max_workers,
            pool_maxsize=max_workers,
            max_retries=3,
        )
        session.mount('http://', adapter)
        session.mount('https://', adapter)

        def fetch_chunk(z_offset: tuple[int, int]) -> tuple[int, np.ndarray]:
            z_idx, offset = z_offset
            headers = {'Range': f'bytes={offset}-{offset + chunk_size - 1}'}
            resp = session.get(self._path, headers=headers, timeout=60)
            resp.raise_for_status()
            chunk_bytes = resp.content

            # Parse ND2 chunk header
            signature = struct.unpack('<I', chunk_bytes[0:4])[0]
            if signature != 0x0ABECEDA:
                raise ValueError(f"Invalid signature at Z={z_idx}")

            name_len = struct.unpack('<I', chunk_bytes[4:8])[0]
            data_len = struct.unpack('<Q', chunk_bytes[8:16])[0]
            data_start = 16 + name_len
            raw = chunk_bytes[data_start:data_start + data_len]

            frame = self._decode_frame(raw)

            if self._channels_interleaved and frame.ndim == 3:
                comp = self._channel_to_component[c] if c < len(self._channel_to_component) else c
                frame = frame[:, :, comp]

            return (z_idx, frame)

        # Parallel fetch
        output = np.empty((self.num_z, self.height, self.width), dtype=self.dtype)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(fetch_chunk, ci): ci[0] for ci in chunk_info}
            for future in as_completed(futures):
                z_idx, frame = future.result()
                output[z_idx] = frame

        session.close()
        return output

    def to_dask(self, chunks: tuple[int, ...] | None = None) -> "dask.array.Array":
        """Create a lazy dask array for the full dataset.

        Args:
            chunks: Chunk sizes for (T, C, Z, Y, X). Default: one Z-stack per chunk.

        Returns:
            Dask array of shape (T, C, Z, Y, X)
        """
        import dask.array as da

        if chunks is None:
            # Default: chunk by T and C (one Z-stack per chunk)
            chunks = (1, 1, self.num_z, self.height, self.width)

        def read_block(block_id: tuple[int, ...]) -> np.ndarray:
            t, c, z_start, y_start, x_start = block_id
            # For simplicity, read full Z-stack and slice
            zstack = self.read_zstack(t=t, c=c, s=0)
            return zstack[np.newaxis, np.newaxis, ...]  # Add T, C dims

        return da.map_blocks(
            read_block,
            chunks=chunks,
            dtype=self.dtype,
            meta=np.array([], dtype=self.dtype),
        )


# Convenience function matching nd2.imread signature
def imread(
    path: str,
    *,
    dask: bool = False,
    **kwargs: Any,
) -> np.ndarray | "dask.array.Array":
    """Read an ND2 file via fsspec.

    Args:
        path: Local path or URL to ND2 file
        dask: If True, return lazy dask array instead of numpy
        **kwargs: Passed to ND2FsspecReader

    Returns:
        NumPy array of shape (T, C, Z, Y, X) or dask equivalent
    """
    with ND2FsspecReader(path, **kwargs) as reader:
        if dask:
            return reader.to_dask()

        # Read full dataset
        shape = reader.shape
        output = np.empty(shape, dtype=reader.dtype)

        for t in range(shape[0]):
            for c in range(shape[1]):
                output[t, c] = reader.read_zstack(t=t, c=c, s=0)

        return output


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) < 2:
        print("Usage: python nd2_fsspec_reader.py <path_to_nd2_file>")
        sys.exit(1)

    path = sys.argv[1]

    with ND2FsspecReader(path) as reader:
        print(f"Shape: {reader.shape}")
        print(f"Channels: {reader.channels}")
        print(f"Dtype: {reader.dtype}")

        # Read first Z-stack
        zstack = reader.read_zstack(t=0, c=0, max_workers=8)
        print(f"Z-stack shape: {zstack.shape}")
        print(f"Z-stack stats: min={zstack.min()}, max={zstack.max()}, mean={zstack.mean():.1f}")
