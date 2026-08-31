"""Per-subblock acquisition times from Zeiss CZI files.

ZEN stamps every subblock it writes with the wall-clock time it was acquired,
in that subblock's own metadata (``METADATA/Tags/AcquisitionTime``). That record
is the CZI counterpart of the ND2 ``CustomData|AcqTimesCache!`` array: it says
what the acquisition *did*, as opposed to the interval the experiment was
*configured* with, which is all the file-level metadata carries.

``pylibczirw`` -- the CZI reader BFS2 uses everywhere else -- exposes subblock
*coordinates* but not subblock *metadata*, and the GPL ``aicspylibczi`` that
would is an opt-in extra. So this module walks the CZI segment structure
directly, reading only:

- the file header (position 0), for the subblock-directory, metadata and
  attachment-directory offsets,
- the subblock directory, for each subblock's coordinates and file position,
- each selected subblock's metadata block (a few KB),
- the ``TimeStamps`` (``CZTIMS``) attachment, a coarser second timing record for
  files whose subblocks carry no ``AcquisitionTime``.

No pixel data is read. The format layout is the public ZISRAW segment schema:
each segment is a 32-byte header (16-byte id, allocated size, used size)
followed by its data.
"""

from __future__ import annotations

import logging
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

logger = logging.getLogger(__name__)

_SEGMENT_HEADER = struct.Struct("<16sqq")  # id, allocated size, used size
_FILE_HEADER = struct.Struct("<iiii16s16siqqiq")
_DIRECTORY_ENTRY = struct.Struct("<2siqiiBB4si")
_DIMENSION_ENTRY = struct.Struct("<4siifi")
_SUBBLOCK_HEADER = struct.Struct("<iiq")  # metadata size, attachment size, data size
_METADATA_HEADER = struct.Struct("<ii")  # xml size, attachment size
_ATTACHMENT_ENTRY = struct.Struct("<2s10sqi16s8s80s")  # schema A1: ..., position, ..., type, name
_TIME_STAMPS_HEADER = struct.Struct("<ii")  # size, number of stamps

# A subblock's DirectoryEntryDV area is padded out to this many bytes before the
# metadata starts, unless the entry itself is longer (many dimension entries).
_SUBBLOCK_ENTRY_PADDING = 240
_DIRECTORY_RESERVED = 124  # bytes between the directory's entry count and its entries
_METADATA_RESERVED = 248  # bytes between the metadata segment's sizes and its XML
_ATTACHMENT_DIRECTORY_RESERVED = 252  # bytes between the attachment directory's count and its entries
# An attachment segment's content follows its size (4), reserved (12), the
# repeated attachment entry (128), and more reserved (112).
_ATTACHMENT_CONTENT_OFFSET = 4 + 12 + _ATTACHMENT_ENTRY.size + 112
# Subblock metadata runs ~1-2 KB; one read of this size usually captures it whole.
_METADATA_PREFETCH = 8192
# Concurrent metadata reads for a remote file, where each is a separate range
# request and latency, not bandwidth, sets the pace. Local files are read in
# file-position order through one handle instead, which the OS reads ahead.
_REMOTE_READ_WORKERS = 16

# Parsed subblock directories, keyed by path. A time-lapse can hold >100k
# subblocks, so the directory is megabytes and profiling several scenes of one
# file would otherwise re-read it per scene. Bounded because presigned URLs mint
# a new key per signature; oldest key is evicted first.
_directory_cache: dict[str, list[CZISubBlock]] = {}
_directory_cache_lock = threading.Lock()
_DIRECTORY_CACHE_MAX_FILES = 4


@dataclass(frozen=True)
class CZISubBlock:
    """One subblock's position in the file and its dimension coordinates."""

    file_position: int
    entry_size: int
    """Bytes the subblock's directory entry occupies inside the subblock segment."""
    coordinates: dict[str, int] = field(default_factory=dict)
    """Dimension start indices, e.g. ``{"T": 3, "Z": 0, "C": 1, "S": 2}``."""

    def index(self, dimension: str) -> int:
        """Index along ``dimension``, or 0 for a dimension the file does not use."""
        return self.coordinates.get(dimension, 0)


class CZIByteSource:
    """Random-access byte reads over a local path or a remote URL.

    Remote reads go through the same pooled-session/fsspec range fetcher the ND2
    reader uses, so ``s3://`` and ``https://`` CZIs work without downloading the
    file.
    """

    def __init__(self, path: str) -> None:
        from .remote_file_utils import is_remote_url

        self.path = str(path)
        self.is_remote = is_remote_url(self.path)
        self._file = None if self.is_remote else open(self.path, "rb")

    def read(self, offset: int, size: int) -> bytes:
        """Read ``size`` bytes at ``offset``."""
        if size <= 0:
            return b""
        if self._file is not None:
            self._file.seek(offset)
            return self._file.read(size)

        from .remote_file_utils import _fetch_byte_range

        return _fetch_byte_range(self.path, offset, size)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> CZIByteSource:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _segment_data_offset(source: CZIByteSource, position: int, expected_id: bytes) -> tuple[int, int]:
    """Return ``(data offset, data size)`` for the segment at ``position``.

    Raises:
        ValueError: If the segment id is not ``expected_id`` -- the position came
            from the file's own directory, so a mismatch means the file is
            truncated or not a CZI, and reading on would return arbitrary bytes.
    """
    header = source.read(position, _SEGMENT_HEADER.size)
    if len(header) < _SEGMENT_HEADER.size:
        raise ValueError(f"{Path(source.path).name}: truncated at byte {position}; no segment header there")
    segment_id, allocated_size, used_size = _SEGMENT_HEADER.unpack(header)
    segment_id = segment_id.rstrip(b"\x00")
    if segment_id != expected_id:
        raise ValueError(
            f"{Path(source.path).name}: expected a {expected_id.decode()} segment at byte {position}, "
            f"found {segment_id.decode('utf-8', 'replace')!r}"
        )
    return position + _SEGMENT_HEADER.size, (used_size or allocated_size)


def read_file_header(source: CZIByteSource) -> tuple[int, int]:
    """Return ``(subblock directory position, metadata position)`` from the CZI header."""
    offset, _size = _segment_data_offset(source, 0, b"ZISRAWFILE")
    fields = _FILE_HEADER.unpack(source.read(offset, _FILE_HEADER.size))
    directory_position = fields[7]
    metadata_position = fields[8]
    return directory_position, metadata_position


def parse_subblock_directory(data: bytes) -> list[CZISubBlock]:
    """Parse a ZISRAWDIRECTORY segment body into one entry per subblock."""
    entry_count = struct.unpack_from("<i", data, 0)[0]
    cursor = 4 + _DIRECTORY_RESERVED
    blocks: list[CZISubBlock] = []

    for _ in range(entry_count):
        (
            schema,
            _pixel_type,
            file_position,
            _file_part,
            _compression,
            _pyramid_type,
            _reserved1,
            _reserved2,
            dimension_count,
        ) = _DIRECTORY_ENTRY.unpack_from(data, cursor)
        if schema != b"DV":
            raise ValueError(f"Unsupported CZI directory entry schema {schema!r}; expected b'DV'")
        cursor += _DIRECTORY_ENTRY.size

        coordinates: dict[str, int] = {}
        for _ in range(dimension_count):
            dimension, start, _size, _start_coordinate, _stored_size = _DIMENSION_ENTRY.unpack_from(data, cursor)
            coordinates[dimension.rstrip(b"\x00").decode("ascii", "replace")] = start
            cursor += _DIMENSION_ENTRY.size

        blocks.append(
            CZISubBlock(
                file_position=file_position,
                entry_size=_DIRECTORY_ENTRY.size + dimension_count * _DIMENSION_ENTRY.size,
                coordinates=coordinates,
            )
        )

    return blocks


def read_subblock_directory(source: CZIByteSource) -> list[CZISubBlock]:
    """Read and parse the whole subblock directory of a CZI.

    Cached per path: on a real time-lapse the directory is megabytes, and every
    scene profiled from the same file would otherwise re-read and re-parse it.
    """
    with _directory_cache_lock:
        cached = _directory_cache.get(source.path)
    if cached is not None:
        return cached

    directory_position, _metadata_position = read_file_header(source)
    offset, size = _segment_data_offset(source, directory_position, b"ZISRAWDIRECTORY")
    blocks = parse_subblock_directory(source.read(offset, size))

    with _directory_cache_lock:
        _directory_cache[source.path] = blocks
        while len(_directory_cache) > _DIRECTORY_CACHE_MAX_FILES:
            _directory_cache.pop(next(iter(_directory_cache)))
    return blocks


def clear_subblock_directory_cache() -> None:
    """Drop every cached subblock directory."""
    with _directory_cache_lock:
        _directory_cache.clear()


@dataclass(frozen=True)
class CZIAttachment:
    """One entry of the attachment directory."""

    file_position: int
    content_file_type: str
    """Content schema, e.g. ``CZTIMS`` for time stamps, ``CZFOC`` for focus positions."""
    name: str


def parse_attachment_directory(data: bytes) -> list[CZIAttachment]:
    """Parse a ZISRAWATTDIR segment body into one entry per attachment."""
    entry_count = struct.unpack_from("<i", data, 0)[0]
    cursor = 4 + _ATTACHMENT_DIRECTORY_RESERVED
    attachments: list[CZIAttachment] = []

    for _ in range(entry_count):
        schema, _reserved, file_position, _file_part, _guid, content_file_type, name = _ATTACHMENT_ENTRY.unpack_from(
            data, cursor
        )
        if schema != b"A1":
            raise ValueError(f"Unsupported CZI attachment entry schema {schema!r}; expected b'A1'")
        attachments.append(
            CZIAttachment(
                file_position=file_position,
                content_file_type=content_file_type.rstrip(b"\x00").decode("ascii", "replace"),
                name=name.rstrip(b"\x00").decode("utf-8", "replace"),
            )
        )
        cursor += _ATTACHMENT_ENTRY.size

    return attachments


def read_attachment_directory(source: CZIByteSource) -> list[CZIAttachment]:
    """Read the attachment directory, or an empty list if the file has none."""
    offset, _size = _segment_data_offset(source, 0, b"ZISRAWFILE")
    attachment_directory_position = _FILE_HEADER.unpack(source.read(offset, _FILE_HEADER.size))[10]
    if attachment_directory_position <= 0:
        return []
    directory_offset, size = _segment_data_offset(source, attachment_directory_position, b"ZISRAWATTDIR")
    return parse_attachment_directory(source.read(directory_offset, size))


def parse_time_stamps(content: bytes) -> np.ndarray:
    """Decode a ``CZTIMS`` attachment body into seconds from the start of acquisition.

    Layout is ``int32 size, int32 count, float64 stamps[count]``. The declared
    count wins over the byte length, since the attachment may be allocated larger
    than it is filled.
    """
    if len(content) < _TIME_STAMPS_HEADER.size:
        return np.empty(0, dtype=np.float64)
    _size, count = _TIME_STAMPS_HEADER.unpack_from(content, 0)
    available = (len(content) - _TIME_STAMPS_HEADER.size) // 8
    count = max(0, min(count, available))
    return np.frombuffer(content, dtype=np.float64, count=count, offset=_TIME_STAMPS_HEADER.size).copy()


def read_time_stamps(source: CZIByteSource) -> np.ndarray | None:
    """Read the ``TimeStamps`` (``CZTIMS``) attachment, in seconds from acquisition start.

    This is the file's second timing record, coarser than the per-subblock
    ``AcquisitionTime`` stamps: it carries no coordinates, so what each entry
    refers to has to be inferred from how many there are. Returns ``None`` when
    the file has no such attachment.
    """
    for attachment in read_attachment_directory(source):
        if attachment.content_file_type != "CZTIMS" and attachment.name != "TimeStamps":
            continue
        offset, _size = _segment_data_offset(source, attachment.file_position, b"ZISRAWATTACH")
        data_size = struct.unpack("<i", source.read(offset, 4))[0]
        content = source.read(offset + _ATTACHMENT_CONTENT_OFFSET, data_size)
        stamps = parse_time_stamps(content)
        if stamps.size:
            return stamps
        logger.debug("%s: TimeStamps attachment is empty", Path(source.path).name)
    return None


def parse_acquisition_time(metadata_xml: bytes) -> datetime | None:
    """Extract ``METADATA/Tags/AcquisitionTime`` from a subblock's metadata.

    ZEN writes the timestamp as UTC (``...Z``); one written without an offset is
    read as UTC too, so every returned value is timezone-aware and differences
    between subblocks never raise on mixed naive/aware operands.

    Returns ``None`` when the subblock carries no acquisition timestamp, which
    is how a file that ZEN wrote without per-plane timing reports itself.
    """
    if not metadata_xml.strip():
        return None
    try:
        root = ElementTree.fromstring(metadata_xml)
    except ElementTree.ParseError as e:
        logger.debug("Unparseable subblock metadata: %s", e)
        return None

    for element in root.iter():
        # Tag may be namespaced ({ns}AcquisitionTime) depending on ZEN version.
        if element.tag.rpartition("}")[2] != "AcquisitionTime":
            continue
        text = (element.text or "").strip()
        if not text:
            continue
        try:
            stamp = datetime.fromisoformat(text)
        except ValueError:
            logger.debug("Unparseable AcquisitionTime %r", text)
            return None
        return stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=UTC)
    return None


def read_subblock_acquisition_time(source: CZIByteSource, block: CZISubBlock) -> datetime | None:
    """Read one subblock's acquisition timestamp."""
    # Segment data holds: 16-byte sizes header, the directory entry padded out to
    # _SUBBLOCK_ENTRY_PADDING, then the metadata XML.
    data_offset = block.file_position + _SEGMENT_HEADER.size
    metadata_offset = data_offset + _SUBBLOCK_HEADER.size + max(_SUBBLOCK_ENTRY_PADDING, block.entry_size)

    window = source.read(
        data_offset, _SUBBLOCK_HEADER.size + max(_SUBBLOCK_ENTRY_PADDING, block.entry_size) + _METADATA_PREFETCH
    )
    if len(window) < _SUBBLOCK_HEADER.size:
        return None
    metadata_size, _attachment_size, _data_size = _SUBBLOCK_HEADER.unpack_from(window, 0)
    if metadata_size <= 0:
        return None

    start = metadata_offset - data_offset
    metadata = window[start : start + metadata_size]
    if len(metadata) < metadata_size:
        # Metadata longer than the prefetch window; fetch exactly what is left.
        metadata = source.read(metadata_offset, metadata_size)
    return parse_acquisition_time(metadata)


def read_acquisition_times(source: CZIByteSource, blocks: list[CZISubBlock]) -> list[datetime | None]:
    """Read acquisition timestamps for ``blocks``, preserving their order.

    Remote files are read concurrently (each subblock is its own range request);
    local files are read in file-position order through a single handle.
    """
    if not blocks:
        return []

    if source.is_remote:
        with ThreadPoolExecutor(max_workers=_REMOTE_READ_WORKERS) as pool:
            return list(pool.map(lambda b: read_subblock_acquisition_time(source, b), blocks))

    order = sorted(range(len(blocks)), key=lambda i: blocks[i].file_position)
    times: list[datetime | None] = [None] * len(blocks)
    for i in order:
        times[i] = read_subblock_acquisition_time(source, blocks[i])
    return times


def read_file_metadata_xml(source: CZIByteSource) -> bytes:
    """Read the file-level XML metadata block (``ZISRAWMETADATA``)."""
    _directory_position, metadata_position = read_file_header(source)
    offset, _size = _segment_data_offset(source, metadata_position, b"ZISRAWMETADATA")
    xml_size, _attachment_size = _METADATA_HEADER.unpack(source.read(offset, _METADATA_HEADER.size))
    return source.read(offset + _METADATA_HEADER.size + _METADATA_RESERVED, xml_size)


def parse_nominal_interval_s(metadata_xml: bytes) -> float | None:
    """Best-effort read of the *configured* timelapse interval, in seconds.

    Where ND2 has one canonical ``dPeriod``, CZI records the requested interval
    in more than one place depending on ZEN version, so both known spellings are
    tried and ``None`` is returned when neither is present. This value is context
    for the measured intervals, never a substitute for them.

    Only a positive duration is accepted, and the first spelling is read from the
    ``T`` dimension specifically. Searching every ``Interval`` element instead
    returns the ``Z`` dimension's step -- a distance in micrometres, negative
    whenever the stack was scanned downward -- for any file that declares no time
    interval, which is most of a lattice cohort.
    """
    if not metadata_xml.strip():
        return None
    try:
        root = ElementTree.fromstring(metadata_xml)
    except ElementTree.ParseError as e:
        logger.debug("Unparseable CZI metadata XML: %s", e)
        return None

    def local(element: ElementTree.Element) -> str:
        return element.tag.rpartition("}")[2]

    # Form 1: Information/Image/Dimensions/T/Positions/Interval/Increment (seconds).
    for dimensions in root.iter():
        if local(dimensions) != "Dimensions":
            continue
        for dimension in dimensions:
            if local(dimension) != "T":
                continue
            for element in dimension.iter():
                if local(element) != "Interval":
                    continue
                for child in element.iter():
                    if local(child) != "Increment" or not (child.text or "").strip():
                        continue
                    try:
                        seconds = float(child.text.strip())
                    except ValueError:
                        continue
                    if seconds > 0:
                        return seconds

    # Form 2: TimeSeriesSetup/Interval/TimeSpan with a Value and a unit. Scoped to
    # that path: the same setup block holds a Duration/TimeSpan (the run's total
    # length, 900 min on a cohort file whose interval was seconds) and a
    # StartMode/StopMode/Pause*/Manual TimeSpan apiece (0.001 ms placeholders).
    # Taking whichever TimeSpan came first reported those as the interval.
    for setup in root.iter():
        if local(setup) != "TimeSeriesSetup":
            continue
        for interval in setup.iter():
            if local(interval) != "Interval":
                continue
            for element in interval:
                if local(element) != "TimeSpan":
                    continue
                value_text: str | None = None
                for child in element.iter():
                    if local(child) == "Value":
                        value_text = (child.text or "").strip()
                if not value_text:
                    continue
                try:
                    # ``Value`` is in seconds. ``DefaultUnitFormat`` is how ZEN
                    # displays it, not what it is measured in: files declaring
                    # Value=60 with DefaultUnitFormat=min carry a T-dimension
                    # Increment of 60.0004 s and measure 60.023 s between stacks,
                    # and Value=600/min measures 600.23 s in a file whose own name
                    # says "10min x 28". Multiplying by the unit turned those into
                    # 3600 s and 36000 s.
                    seconds = float(value_text)
                except ValueError:
                    continue
                # A declared interval of zero is ZEN's "as fast as possible": the
                # run has no requested cadence to compare the measurements to.
                if seconds > 0:
                    return seconds

    return None
