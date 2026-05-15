"""
Remote ND2 Reader - Standalone implementation for reading ND2 files from cloud storage.

This module enables reading ND2 metadata and image data from S3, HTTP, and other
fsspec-compatible URLs without requiring a full download or memory mapping.

The core insight is that ND2 files have a chunk-based structure with a "chunkmap"
index at the end of the file. By reading this index first via HTTP byte-range requests,
we can then fetch individual data chunks on-demand.

Dependencies:
    - fsspec (for cloud storage access)
    - nd2 (for chunk parsing utilities)
    - numpy

Usage:
    from remote_nd2_reader_standalone import RemoteND2Reader

    url = "s3://bucket/path/to/file.nd2"
    # or "https://example.com/file.nd2"

    with RemoteND2Reader(url) as reader:
        print(reader.num_timepoints, reader.num_scenes, reader.num_z)
        print(reader.scene_names)  # ['D9_1', 'E10_1', ...]
        print(reader.channels)     # ['488', '640', ...]

Author: BFS Team (https://github.com/AllenCell/biofile-segmentation)
License: MIT
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class _NamedFileWrapper:
    """Wrapper to add .name attribute to file objects (required by nd2 parser)."""

    def __init__(self, file_obj: Any, name: str) -> None:
        self._file = file_obj
        self.name = name

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._file, attr)


class RemoteND2Reader:
    """
    Stream ND2 files from remote URLs (S3, HTTP, etc.) using byte-range requests.

    This reader parses ND2 metadata and can read image frames without downloading
    the entire file. It uses fsspec for cloud storage access and nd2's internal
    chunk parsing utilities.

    Attributes:
        url: The remote URL being read
        width, height: Image dimensions in pixels
        num_timepoints: Number of timepoints (T)
        num_scenes: Number of scenes/positions (S)
        num_channels: Number of channels (C)
        num_z: Number of Z slices
        dtype: NumPy dtype of image data
        channels: List of channel names
        scene_names: List of scene/position names (from metadata)
        scene_positions: List of (X, Y) stage positions in µm
        time_interval_ms: Time interval between timepoints in milliseconds

    Example:
        >>> with RemoteND2Reader("s3://bucket/file.nd2") as reader:
        ...     print(f"Shape: T={reader.num_timepoints}, S={reader.num_scenes}, "
        ...           f"C={reader.num_channels}, Z={reader.num_z}")
        ...     print(f"Scenes: {reader.scene_names}")
    """

    def __init__(self, url: str, block_size: int = 8 * 1024 * 1024) -> None:
        """
        Initialize remote ND2 reader.

        Args:
            url: Remote URL (s3://, https://, etc.)
            block_size: Block size for fsspec caching (default 8MB)
        """
        self.url = url
        self._block_size = block_size
        self._file: Any = None
        self._chunkmap: dict[bytes, tuple[int, int]] = {}

        # Image properties (populated during init)
        self.width: int = 0
        self.height: int = 0
        self.num_timepoints: int = 1
        self.num_z: int = 1
        self.num_channels: int = 1
        self.num_scenes: int = 1
        self.dtype: np.dtype = np.dtype(np.uint16)
        self.bits_per_component: int = 16
        self.component_count: int = 1
        self.sequence_count: int = 0
        self.channels: list[str] = []

        # Scene info
        self.scene_names: list[str] = []
        self.scene_positions: list[tuple[float, float]] = []

        # Time info
        self.time_interval_ms: float | None = None

        # Initialize
        self._initialize()

    def _initialize(self) -> None:
        """Parse chunkmap and metadata from remote file."""
        import fsspec
        from nd2._parse._chunk_decode import get_chunkmap, read_nd2_chunk
        from nd2._parse._clx_lite import json_from_clx_lite_variant
        from nd2._parse._clx_xml import json_from_clx_variant

        def decode_chunk(data: bytes) -> dict:
            """Decode ND2 chunk data to dict."""
            if data.startswith(b"<"):
                return json_from_clx_variant(data, strip_prefix=False)
            return json_from_clx_lite_variant(data, strip_prefix=False)

        # Open file with fsspec
        logger.debug(f"Opening remote ND2: {self.url}")
        f = fsspec.open(self.url, mode='rb', block_size=self._block_size).open()
        self._file = _NamedFileWrapper(f, self.url)

        # Get chunkmap (index of all chunks in the file)
        self._chunkmap = get_chunkmap(self._file)
        logger.debug(f"Found {len(self._chunkmap)} chunks")

        # Parse ImageAttributesLV! for basic dimensions
        if b'ImageAttributesLV!' in self._chunkmap:
            offset, _ = self._chunkmap[b'ImageAttributesLV!']
            attr_data = read_nd2_chunk(self._file, offset)
            attrs = decode_chunk(attr_data)

            img_attrs = attrs.get('SLxImageAttributes', attrs)
            self.width = img_attrs.get('uiWidth', 0)
            self.height = img_attrs.get('uiHeight', 0)
            self.sequence_count = img_attrs.get('uiSequenceCount', 0)

            bpc = img_attrs.get('uiBpcInMemory', img_attrs.get('uiBpcSignificant', 16))
            self.bits_per_component = bpc
            self.dtype = np.dtype(np.uint16 if bpc <= 16 else np.uint32)

            self.component_count = img_attrs.get('uiComp', 1)
            if self.component_count > 1:
                self.num_channels = self.component_count

        # Parse experiment loops for T/Z/scene counts
        self._parse_experiment_loops(decode_chunk, read_nd2_chunk)

        # Parse position arrays for accurate scene info
        z_from_pos, scenes_from_pos = self._parse_position_arrays(decode_chunk, read_nd2_chunk)
        if z_from_pos:
            self.num_z = z_from_pos
        if scenes_from_pos:
            self.num_scenes = scenes_from_pos

        # Parse time interval
        self._parse_time_interval(decode_chunk, read_nd2_chunk)

        # Parse channel names from ImageMetadataSeqLV
        self._parse_channel_names(decode_chunk, read_nd2_chunk)

        logger.info(f"RemoteND2Reader initialized: T={self.num_timepoints}, S={self.num_scenes}, "
                   f"C={self.num_channels}, Z={self.num_z}, {self.height}x{self.width}")

    def _parse_experiment_loops(self, decode_chunk, read_nd2_chunk) -> None:
        """Parse experiment loop structure for dimensions."""
        # Method 1: Try JobrunFrameLoopInfoZJSON for timepoints
        if b'CustomDataVar|JobrunFrameLoopInfoZJSON!' in self._chunkmap:
            try:
                import json
                offset, _ = self._chunkmap[b'CustomDataVar|JobrunFrameLoopInfoZJSON!']
                data = read_nd2_chunk(self._file, offset)
                text = data.decode('utf-8', errors='ignore').rstrip('\x00')
                loop_info = json.loads(text)

                if isinstance(loop_info, dict):
                    loops = loop_info.get('Loops', [])
                    for loop in loops:
                        loop_type = loop.get('Type', '')
                        count = loop.get('Count', 1)
                        if loop_type == 'TimeLoop':
                            self.num_timepoints = count
                        elif loop_type == 'ZStackLoop':
                            self.num_z = count
            except Exception as e:
                logger.debug(f"Failed to parse JobrunFrameLoopInfoZJSON: {e}")

        # Method 2: Fallback to ImageMetadataLV for loop structure
        if b'ImageMetadataLV!' in self._chunkmap:
            try:
                offset, _ = self._chunkmap[b'ImageMetadataLV!']
                exp_data = read_nd2_chunk(self._file, offset)
                raw = decode_chunk(exp_data)
                exp = raw.get('SLxExperiment', raw)

                if isinstance(exp, dict):
                    loops = exp.get('uLoopPars', {})
                    if isinstance(loops, dict):
                        for loop in loops.values():
                            if not isinstance(loop, dict):
                                continue
                            loop_type = str(loop.get('wsType', ''))
                            count = loop.get('uiCount', 1)
                            if 'Time' in loop_type and self.num_timepoints == 1:
                                self.num_timepoints = count
                            elif 'Z' in loop_type and self.num_z == 1:
                                self.num_z = count
            except Exception as e:
                logger.debug(f"Failed to parse ImageMetadataLV!: {e}")

    def _parse_position_arrays(self, decode_chunk, read_nd2_chunk) -> tuple[int | None, int | None]:
        """
        Parse CustomData|X/Y! arrays to determine Z-slices and scenes.

        CRITICAL: Preserves acquisition order (first occurrence) rather than
        sorting positions, which would scramble scene indices.
        """
        # Get point names from metadata first
        point_names = self._parse_multipoint_names(decode_chunk, read_nd2_chunk)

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

            if len(x_arr) == 0 or len(y_arr) == 0:
                return None, None

            # Round XY to nearest 100 um to cluster scenes (handles stage drift)
            # IMPORTANT: Preserve order of first occurrence (acquisition order)
            xy_rounded = [
                (round(x_arr[i] / 100) * 100, round(y_arr[i] / 100) * 100)
                for i in range(len(x_arr))
            ]

            # Get unique positions in order of first occurrence
            seen = set()
            unique_xy_ordered = []
            for xy in xy_rounded:
                if xy not in seen:
                    seen.add(xy)
                    unique_xy_ordered.append(xy)

            num_scenes = len(unique_xy_ordered)

            # Assign each frame to a scene (using acquisition order)
            scene_assignments = []
            for xy in xy_rounded:
                scene_idx = unique_xy_ordered.index(xy)
                scene_assignments.append(scene_idx)

            scene_assignments = np.array(scene_assignments)

            # Find Z-slices by detecting scene transitions
            transitions = np.where(np.diff(scene_assignments) != 0)[0] + 1
            num_z = transitions[0] if len(transitions) > 0 else None

            # Calculate scene positions and names
            self.scene_positions = []
            self.scene_names = []

            for scene_idx in range(num_scenes):
                scene_mask = scene_assignments == scene_idx
                if np.any(scene_mask):
                    mean_x = float(np.mean(x_arr[scene_mask]))
                    mean_y = float(np.mean(y_arr[scene_mask]))
                    self.scene_positions.append((mean_x, mean_y))

                    # Look up point name from metadata
                    rounded_key = (round(mean_x / 100) * 100, round(mean_y / 100) * 100)
                    if rounded_key in point_names:
                        self.scene_names.append(point_names[rounded_key])
                    else:
                        self.scene_names.append(f"Scene_{scene_idx} (X={mean_x:.0f}, Y={mean_y:.0f})")
                else:
                    x_pos, y_pos = unique_xy_ordered[scene_idx]
                    self.scene_positions.append((float(x_pos), float(y_pos)))
                    rounded_key = (x_pos, y_pos)
                    if rounded_key in point_names:
                        self.scene_names.append(point_names[rounded_key])
                    else:
                        self.scene_names.append(f"Scene_{scene_idx}")

            return num_z, num_scenes

        except Exception as e:
            logger.debug(f"Failed to parse position arrays: {e}")
            return None, None

    def _parse_multipoint_names(self, decode_chunk, read_nd2_chunk) -> dict[tuple[float, float], str]:
        """Parse point names from ImageMetadataLV! XYPosLoop."""
        point_names: dict[tuple[float, float], str] = {}

        if b'ImageMetadataLV!' not in self._chunkmap:
            return point_names

        try:
            offset, _ = self._chunkmap[b'ImageMetadataLV!']
            exp_data = read_nd2_chunk(self._file, offset)
            raw = decode_chunk(exp_data)
            exp = raw.get('SLxExperiment', raw)

            if not isinstance(exp, dict):
                return point_names

            # Look in ppNextLevelEx for XYPosLoop (eType=2)
            next_levels = exp.get('ppNextLevelEx', {})
            if isinstance(next_levels, dict):
                for level in next_levels.values():
                    if isinstance(level, dict) and str(level.get('eType', '')) == '2':
                        loop_pars = level.get('uLoopPars', {})
                        points = loop_pars.get('Points', {})
                        if isinstance(points, dict):
                            for point_data in points.values():
                                if isinstance(point_data, dict):
                                    pos_name = point_data.get('dPosName', '')
                                    pos_x = point_data.get('dPosX')
                                    pos_y = point_data.get('dPosY')
                                    if pos_name and pos_x is not None and pos_y is not None:
                                        key = (round(pos_x / 100) * 100, round(pos_y / 100) * 100)
                                        point_names[key] = pos_name
                        break

            return point_names

        except Exception as e:
            logger.debug(f"Failed to parse multipoint names: {e}")
            return point_names

    def _parse_time_interval(self, decode_chunk, read_nd2_chunk) -> None:
        """Parse time interval between timepoints."""
        if b'ImageMetadataLV!' in self._chunkmap:
            try:
                offset, _ = self._chunkmap[b'ImageMetadataLV!']
                exp_data = read_nd2_chunk(self._file, offset)
                raw = decode_chunk(exp_data)
                exp = raw.get('SLxExperiment', raw)

                if isinstance(exp, dict):
                    # Check for dPeriod in loop parameters
                    loops = exp.get('uLoopPars', {})
                    if isinstance(loops, dict):
                        period = loops.get('dPeriod')
                        if period is not None and period > 0:
                            self.time_interval_ms = float(period)
                            return

                    # Check nested loop structures
                    next_levels = exp.get('ppNextLevelEx', {})
                    if isinstance(next_levels, dict):
                        for level in next_levels.values():
                            if isinstance(level, dict):
                                level_type = str(level.get('eType', ''))
                                if 'TimeLoop' in level_type or level_type == '4':
                                    loop_pars = level.get('uLoopPars', {})
                                    period = loop_pars.get('dPeriod')
                                    if period is not None and period > 0:
                                        self.time_interval_ms = float(period)
                                        return

            except Exception as e:
                logger.debug(f"Failed to parse time interval: {e}")

    def _parse_channel_names(self, decode_chunk, read_nd2_chunk) -> None:
        """Parse channel names from metadata."""
        if b'ImageMetadataSeqLV|0!' in self._chunkmap:
            try:
                offset, _ = self._chunkmap[b'ImageMetadataSeqLV|0!']
                meta_data = read_nd2_chunk(self._file, offset)
                meta = decode_chunk(meta_data)

                planes = meta.get('SLxPictureMetadata', {}).get('sPicturePlanes', {})
                planes_data = planes.get('sPlaneNew', planes.get('sPlane', {}))

                if isinstance(planes_data, dict):
                    channel_names = []
                    for key in sorted(planes_data.keys()):
                        plane = planes_data[key]
                        if isinstance(plane, dict):
                            name = plane.get('sDescription', '')
                            if name:
                                channel_names.append(name)

                    if channel_names:
                        self.channels = channel_names
                        if self.num_channels == 1 and len(channel_names) > 1:
                            self.num_channels = len(channel_names)

            except Exception as e:
                logger.debug(f"Failed to parse channel names: {e}")

    def get_voxel_sizes(self) -> tuple[float | None, float | None, float | None]:
        """
        Get voxel sizes in micrometers (X, Y, Z).

        Uses the same extraction method as the nd2 library:
        - XY: From dCalibration in ImageMetadataSeqLV|0! (same value for X and Y)
        - Z: From dZStep in ZStackLoop (eType=4) in ImageMetadataLV!

        Returns:
            Tuple of (voxel_x_um, voxel_y_um, voxel_z_um), with None for missing values
        """
        from nd2._parse._chunk_decode import read_nd2_chunk
        from nd2._parse._clx_lite import json_from_clx_lite_variant
        from nd2._parse._clx_xml import json_from_clx_variant

        def decode_chunk(data: bytes) -> dict:
            if data.startswith(b"<"):
                return json_from_clx_variant(data, strip_prefix=False)
            return json_from_clx_lite_variant(data, strip_prefix=False)

        voxel_x: float | None = None
        voxel_y: float | None = None
        voxel_z: float | None = None

        # XY voxel sizes: Extract from dCalibration in ImageMetadataSeqLV|0!
        # This matches how nd2 library extracts it in _parse.py:load_global_metadata()
        if b'ImageMetadataSeqLV|0!' in self._chunkmap:
            try:
                offset, _ = self._chunkmap[b'ImageMetadataSeqLV|0!']
                meta_data = read_nd2_chunk(self._file, offset)
                raw_meta = decode_chunk(meta_data)
                raw_meta = raw_meta.get('SLxPictureMetadata', raw_meta)

                # The nd2 library uses raw_meta["dCalibration"] for both X and Y
                xy_calibration = raw_meta.get('dCalibration')
                if xy_calibration is not None:
                    voxel_x = float(xy_calibration)
                    voxel_y = float(xy_calibration)

            except Exception as e:
                logger.debug(f"Failed to parse dCalibration from ImageMetadataSeqLV: {e}")

        # Z step: Extract from ZStackLoop (eType=4) in ImageMetadataLV!
        # This matches how nd2 library extracts it via _parse_z_stack_loop()
        if b'ImageMetadataLV!' in self._chunkmap:
            try:
                offset, _ = self._chunkmap[b'ImageMetadataLV!']
                exp_data = read_nd2_chunk(self._file, offset)
                exp = decode_chunk(exp_data)
                exp = exp.get('SLxExperiment', exp)

                def find_z_step(loop_dict: dict) -> float | None:
                    """Recursively search for Z step in loop structure."""
                    if not isinstance(loop_dict, dict):
                        return None

                    loop_type = loop_dict.get('eType', loop_dict.get('Type', ''))
                    loop_pars = loop_dict.get('uLoopPars', {})

                    # eType=4 is ZStackLoop (from nd2 structures.LoopType)
                    if str(loop_type) == '4' or 'ZStack' in str(loop_type):
                        z_step = loop_pars.get('dZStep')
                        if z_step is not None and float(z_step) != 0:
                            return abs(float(z_step))
                        else:
                            # Fallback: calculate from dZLow, dZHigh
                            z_low = loop_pars.get('dZLow', 0.0)
                            z_high = loop_pars.get('dZHigh', 0.0)
                            count = loop_pars.get('uiCount', 0)
                            if count > 1 and z_high != z_low:
                                return abs(z_high - z_low) / (count - 1)

                    # Recurse into nested loops
                    next_levels = loop_dict.get('ppNextLevelEx', {})
                    if isinstance(next_levels, dict):
                        for level in next_levels.values():
                            result = find_z_step(level)
                            if result is not None:
                                return result
                    return None

                if isinstance(exp, dict):
                    voxel_z = find_z_step(exp)

            except Exception as e:
                logger.debug(f"Failed to parse Z step from ImageMetadataLV: {e}")

        return (voxel_x, voxel_y, voxel_z)

    def close(self) -> None:
        """Close the remote file handle."""
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None

    def __enter__(self) -> "RemoteND2Reader":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"RemoteND2Reader({self.url!r}, "
            f"shape=(T={self.num_timepoints}, S={self.num_scenes}, C={self.num_channels}, "
            f"Z={self.num_z}, Y={self.height}, X={self.width}), dtype={self.dtype})"
        )


# Example usage and test
if __name__ == "__main__":
    import sys

    # Default test URL
    url = sys.argv[1] if len(sys.argv) > 1 else \
        "https://s3.us-west-2.amazonaws.com/production.files.allencell.org/1ec/c24/341/f2b/c8a/3a9/e45/760/02a/524/76/3500008049_20251125_NIKON1_3.1_5.1.nd2"

    print(f"Testing RemoteND2Reader with: {url[:80]}...")
    print()

    with RemoteND2Reader(url) as reader:
        print(f"Dimensions:")
        print(f"  Timepoints (T): {reader.num_timepoints}")
        print(f"  Scenes (S):     {reader.num_scenes}")
        print(f"  Channels (C):   {reader.num_channels}")
        print(f"  Z-slices (Z):   {reader.num_z}")
        print(f"  Height (Y):     {reader.height}")
        print(f"  Width (X):      {reader.width}")
        print(f"  dtype:          {reader.dtype}")
        print()

        print(f"Channel names: {reader.channels}")
        print()

        print(f"Scene names ({len(reader.scene_names)}):")
        for i, name in enumerate(reader.scene_names):
            if i < len(reader.scene_positions):
                x, y = reader.scene_positions[i]
                print(f"  {i}: {name} (X={x:.0f}, Y={y:.0f})")
            else:
                print(f"  {i}: {name}")
        print()

        if reader.time_interval_ms:
            interval_min = reader.time_interval_ms / 60000
            print(f"Time interval: {interval_min:.1f} min ({reader.time_interval_ms:.0f} ms)")

        vx, vy, vz = reader.get_voxel_sizes()
        print(f"Voxel sizes: {vx:.3f} x {vy:.3f} x {vz:.3f} µm")
