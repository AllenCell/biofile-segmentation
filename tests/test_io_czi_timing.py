"""CZI records what the acquisition did in each subblock's own metadata.

``pylibczirw`` exposes subblock coordinates but not subblock metadata, so
``bfs2.io.czi_timing`` walks the ZISRAW segment structure itself. Getting an
offset wrong there does not raise -- it returns whatever bytes happen to sit at
the computed position -- so the offset chain is checked against a file written
by libCZI itself, not only against hand-built bytes.
"""

from __future__ import annotations

import struct
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from bfs2.io.czi_timing import (
    _SEGMENT_HEADER,
    _SUBBLOCK_ENTRY_PADDING,
    _SUBBLOCK_HEADER,
    CZIByteSource,
    CZISubBlock,
    clear_subblock_directory_cache,
    parse_acquisition_time,
    parse_attachment_directory,
    parse_nominal_interval_s,
    parse_subblock_directory,
    parse_time_stamps,
    read_attachment_directory,
    read_file_metadata_xml,
    read_subblock_acquisition_time,
    read_subblock_directory,
    read_time_stamps,
)


@pytest.fixture(autouse=True)
def _clear_cache():
    """The subblock directory cache is module-level; keep tests independent."""
    clear_subblock_directory_cache()
    yield
    clear_subblock_directory_cache()


@pytest.fixture
def synthetic_czi(tmp_path: Path) -> Path:
    """A real CZI written by libCZI: 3 timepoints x 2 Z x 2 channels, 8x8 px.

    Pixel values encode the plane (``T * 10 + Z``) so a test can prove it landed
    on the right bytes.
    """
    pyczi = pytest.importorskip("pylibCZIrw.czi", reason="pylibczirw writes the fixture file")

    path = tmp_path / "synthetic.czi"
    with pyczi.create_czi(str(path)) as writer:
        for t in range(3):
            for z in range(2):
                for c in range(2):
                    writer.write(
                        data=np.full((8, 8), t * 10 + z, dtype=np.uint16),
                        plane={"T": t, "Z": z, "C": c},
                        scene=0,
                    )
        writer.write_metadata()
    return path


@pytest.mark.unit
def test_read_subblock_directory_recovers_every_plane(synthetic_czi: Path):
    """Test that the directory yields one entry per written plane with its coordinates."""
    with CZIByteSource(str(synthetic_czi)) as source:
        blocks = read_subblock_directory(source)

    assert len(blocks) == 12, "3 T x 2 Z x 2 C"
    assert {(b.index("T"), b.index("Z"), b.index("C")) for b in blocks} == {
        (t, z, c) for t in range(3) for z in range(2) for c in range(2)
    }
    assert {b.index("S") for b in blocks} == {0}


@pytest.mark.unit
def test_subblock_metadata_offset_lands_exactly_on_the_pixel_data(synthetic_czi: Path):
    """Test the whole offset chain against libCZI's own layout.

    The metadata block ends where the pixel data begins, and the fixture's pixel
    values encode the plane -- so decoding the expected value at
    ``metadata offset + metadata size`` proves the segment header, the size
    header, and the directory-entry padding rule are all right. An off-by-any
    error here reads neighbouring bytes silently.
    """
    with CZIByteSource(str(synthetic_czi)) as source:
        for block in read_subblock_directory(source):
            data_offset = block.file_position + _SEGMENT_HEADER.size
            metadata_size, _attachment_size, data_size = _SUBBLOCK_HEADER.unpack(
                source.read(data_offset, _SUBBLOCK_HEADER.size)
            )
            metadata_offset = data_offset + _SUBBLOCK_HEADER.size + max(_SUBBLOCK_ENTRY_PADDING, block.entry_size)
            pixels = np.frombuffer(source.read(metadata_offset + metadata_size, data_size), dtype=np.uint16)

            expected = block.index("T") * 10 + block.index("Z")
            assert pixels.tolist() == [expected] * 64, (
                f"plane T{block.index('T')} Z{block.index('Z')} C{block.index('C')} decoded to "
                f"{np.unique(pixels)}, expected {expected}: the computed metadata offset is wrong"
            )


@pytest.mark.unit
def test_read_subblock_acquisition_time_absent_tag_returns_none(synthetic_czi: Path):
    """Test that a subblock whose metadata carries no timestamp reports none.

    libCZI writes ``<METADATA><Tags><RetilingId>`` and no ``AcquisitionTime``,
    which is exactly the shape of a file that cannot be profiled.
    """
    with CZIByteSource(str(synthetic_czi)) as source:
        blocks = read_subblock_directory(source)
        assert read_subblock_acquisition_time(source, blocks[0]) is None


@pytest.mark.unit
def test_read_file_metadata_xml_returns_the_image_document(synthetic_czi: Path):
    """Test that the file-level metadata segment is located and read whole."""
    with CZIByteSource(str(synthetic_czi)) as source:
        xml = read_file_metadata_xml(source)

    assert xml.startswith(b"<ImageDocument>")
    assert b"<SizeT>3</SizeT>" in xml


@pytest.mark.unit
def test_read_subblock_directory_is_cached_per_path(synthetic_czi: Path, monkeypatch: pytest.MonkeyPatch):
    """Test that profiling several scenes of one file re-reads the directory once."""
    with CZIByteSource(str(synthetic_czi)) as source:
        first = read_subblock_directory(source)

        def _fail(*_args: object, **_kwargs: object) -> bytes:
            raise AssertionError("directory was re-read instead of served from cache")

        monkeypatch.setattr(source, "read", _fail)
        assert read_subblock_directory(source) is first


def _stamp_subblocks(path: Path, time_of: dict[tuple[int, int, int], str]) -> None:
    """Rewrite each subblock's metadata in place with an ``AcquisitionTime``.

    libCZI writes a fixed-size ``RetilingId`` document per subblock, so the
    replacement is padded to the same length -- the file stays byte-for-byte
    valid, and what is read back is genuine subblock metadata at the genuine
    offset rather than a mock.
    """
    with CZIByteSource(str(path)) as source:
        blocks = read_subblock_directory(source)
        targets = []
        for block in blocks:
            data_offset = block.file_position + _SEGMENT_HEADER.size
            metadata_size = _SUBBLOCK_HEADER.unpack(source.read(data_offset, _SUBBLOCK_HEADER.size))[0]
            metadata_offset = data_offset + _SUBBLOCK_HEADER.size + max(_SUBBLOCK_ENTRY_PADDING, block.entry_size)
            stamp = time_of[block.index("T"), block.index("Z"), block.index("C")]
            document = f"<METADATA><Tags><AcquisitionTime>{stamp}</AcquisitionTime></Tags></METADATA>".encode()
            assert len(document) <= metadata_size, "replacement metadata must fit the subblock's existing block"
            targets.append((metadata_offset, document.ljust(metadata_size, b" ")))

    with open(path, "r+b") as handle:
        for offset, document in targets:
            handle.seek(offset)
            handle.write(document)
    clear_subblock_directory_cache()


def _append_time_stamps_attachment(path: Path, seconds: list[float]) -> None:
    """Append a real ``CZTIMS`` TimeStamps attachment (and its directory) to a CZI.

    libCZI's writer emits no attachments at all, so the segments are appended at
    EOF and the file header's attachment-directory position is patched to point
    at them -- the file stays a valid CZI, and the reader walks it the same way
    it walks a ZEN-written one.
    """
    content = struct.pack("<ii", 8 + 8 * len(seconds), len(seconds)) + struct.pack(f"<{len(seconds)}d", *seconds)

    with open(path, "r+b") as handle:
        handle.seek(0, 2)
        attachment_position = handle.tell()

        def entry(position: int) -> bytes:
            return struct.pack(
                "<2s10sqi16s8s80s",
                b"A1",
                b"\x00" * 10,
                position,
                0,
                b"\x00" * 16,
                b"CZTIMS",
                b"TimeStamps",
            )

        attachment_body = (
            struct.pack("<i", len(content)) + b"\x00" * 12 + entry(attachment_position) + b"\x00" * 112 + content
        )
        handle.write(struct.pack("<16sqq", b"ZISRAWATTACH", len(attachment_body), len(attachment_body)))
        handle.write(attachment_body)

        directory_position = handle.tell()
        directory_body = struct.pack("<i", 1) + b"\x00" * 252 + entry(attachment_position)
        handle.write(struct.pack("<16sqq", b"ZISRAWATTDIR", len(directory_body), len(directory_body)))
        handle.write(directory_body)

        # attachment_directory_position is the last field of the file header,
        # which starts 32 bytes in (after the header segment's own 32-byte id).
        handle.seek(32 + 72)
        handle.write(struct.pack("<q", directory_position))
    clear_subblock_directory_cache()


@pytest.mark.unit
def test_read_time_stamps_reads_an_appended_attachment(synthetic_czi: Path):
    """Test that the CZTIMS attachment is located through the attachment directory.

    libCZI is asked to reopen the file afterwards: if the appended segments were
    malformed the fixture would be a private fiction, and a reader that only
    satisfies itself proves nothing about a ZEN-written file.
    """
    pyczi = pytest.importorskip("pylibCZIrw.czi")
    _append_time_stamps_attachment(synthetic_czi, [0.0, 610.0, 1240.0])

    with CZIByteSource(str(synthetic_czi)) as source:
        assert read_time_stamps(source).tolist() == [0.0, 610.0, 1240.0]

    with pyczi.open_czi(str(synthetic_czi)) as reader:
        assert reader.total_bounding_box["T"] == (0, 3)
        assert np.unique(reader.read(plane={"T": 2, "Z": 1, "C": 0})).tolist() == [21]


@pytest.mark.unit
def test_read_time_stamps_without_attachment_directory_returns_none(synthetic_czi: Path):
    """Test that a file with no attachments at all reports none rather than raising."""
    with CZIByteSource(str(synthetic_czi)) as source:
        assert read_attachment_directory(source) == []
        assert read_time_stamps(source) is None


@pytest.mark.unit
def test_profile_czi_timing_falls_back_to_the_time_stamps_attachment(synthetic_czi: Path):
    """Test that a file with no subblock stamps is still profiled from the attachment.

    One stamp per timepoint of a single-scene file maps unambiguously, so the
    intervals are measured -- but nothing there says how long a stack took, so
    durations stay zero rather than being invented.
    """
    from bfs2.io.timelapse_timing import profile_czi_timing

    _append_time_stamps_attachment(synthetic_czi, [0.0, 610.0, 1240.0])

    profile = profile_czi_timing(str(synthetic_czi))

    assert profile is not None
    assert profile.source == "TimeStamps attachment (per timepoint)"
    assert profile.intervals_s.tolist() == [610.0, 630.0]
    assert profile.durations_s.tolist() == [0.0, 0.0, 0.0]


@pytest.mark.unit
def test_profile_czi_timing_per_subblock_attachment_recovers_durations(synthetic_czi: Path):
    """Test that one stamp per subblock is mapped in file order, durations included."""
    from bfs2.io.timelapse_timing import profile_czi_timing

    with CZIByteSource(str(synthetic_czi)) as source:
        blocks = read_subblock_directory(source)
    order = sorted(blocks, key=lambda b: b.file_position)
    starts = {0: 0.0, 1: 610.0, 2: 1240.0}
    within = {(0, 0): 0.0, (0, 1): 6.0, (1, 0): 13.0, (1, 1): 20.0}
    _append_time_stamps_attachment(
        synthetic_czi,
        [starts[b.index("T")] + within[b.index("Z"), b.index("C")] for b in order],
    )

    profile = profile_czi_timing(str(synthetic_czi))

    assert profile is not None
    assert profile.source == "TimeStamps attachment (per subblock)"
    assert profile.intervals_s.tolist() == [610.0, 630.0]
    assert profile.durations_s.tolist() == [20.0, 20.0, 20.0]


@pytest.mark.unit
def test_profile_czi_timing_prefers_the_attachment_when_it_maps(synthetic_czi: Path):
    """Test that a mappable attachment wins over the per-subblock stamps.

    Reading the attachment is one request; reading AcquisitionTime is one range
    request per subblock, which on a lattice time-lapse runs to hundreds of
    thousands. Both records are checked here as agreeing, which is what real
    files do -- two LLS7 cohort files carrying both agreed to 0.0000 s across
    149 and 36 intervals -- so ``source`` is what distinguishes them.
    """
    from bfs2.io.timelapse_timing import profile_czi_timing

    base = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
    starts = {0: 0.0, 1: 610.0, 2: 1240.0}
    _stamp_subblocks(
        synthetic_czi,
        {
            (t, z, c): (base + timedelta(seconds=starts[t])).isoformat().replace("+00:00", "Z")
            for t in range(3)
            for z in range(2)
            for c in range(2)
        },
    )
    _append_time_stamps_attachment(synthetic_czi, [0.0, 610.0, 1240.0])

    profile = profile_czi_timing(str(synthetic_czi))

    assert profile is not None
    assert profile.source == "TimeStamps attachment (per timepoint)"
    assert profile.intervals_s.tolist() == [610.0, 630.0]


@pytest.mark.unit
def test_profile_czi_timing_reports_the_attachment_even_when_it_disagrees(synthetic_czi: Path):
    """Test the cost of preferring the attachment: a wrong one is now believed.

    The attachment carries no coordinates, so a file whose two timing records
    disagree is reported from the coarser one. That is the accepted trade for
    not issuing a range request per subblock, and ``source`` always names which
    record produced the numbers. No cohort file has shown such a disagreement;
    if one does, this test is where the decision is recorded.
    """
    from bfs2.io.timelapse_timing import profile_czi_timing

    base = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
    starts = {0: 0.0, 1: 610.0, 2: 1240.0}
    _stamp_subblocks(
        synthetic_czi,
        {
            (t, z, c): (base + timedelta(seconds=starts[t])).isoformat().replace("+00:00", "Z")
            for t in range(3)
            for z in range(2)
            for c in range(2)
        },
    )
    _append_time_stamps_attachment(synthetic_czi, [0.0, 100.0, 200.0])

    profile = profile_czi_timing(str(synthetic_czi))

    assert profile is not None
    assert profile.source == "TimeStamps attachment (per timepoint)"
    assert profile.intervals_s.tolist() == [100.0, 100.0]


@pytest.mark.unit
def test_profile_czi_timing_refuses_an_unmappable_stamp_count(synthetic_czi: Path, caplog):
    """Test that a count matching neither subblocks nor timepoints is refused.

    Guessing would attribute real-looking intervals to the wrong timepoints. The
    unmappable attachment falls through to the subblock stamps, which this
    fixture does not carry either, so nothing is measurable.
    """
    from bfs2.io.timelapse_timing import profile_czi_timing

    _append_time_stamps_attachment(synthetic_czi, [0.0, 610.0, 1240.0, 1900.0, 2500.0])  # 5: neither 12 nor 3

    assert profile_czi_timing(str(synthetic_czi)) is None
    assert "neither a usable TimeStamps attachment" in caplog.text


@pytest.mark.unit
def test_parse_time_stamps_trusts_the_declared_count():
    """Test that stamps past the declared count are ignored as unfilled allocation."""
    content = struct.pack("<ii", 24, 2) + struct.pack("<4d", 0.0, 600.0, 0.0, 0.0)

    assert parse_time_stamps(content).tolist() == [0.0, 600.0]


@pytest.mark.unit
@pytest.mark.parametrize(
    "content",
    [b"", b"\x00\x00", struct.pack("<ii", 8, 0)],
)
def test_parse_time_stamps_empty_or_truncated_is_empty(content: bytes):
    """Test that an empty or truncated attachment yields no stamps rather than junk."""
    assert parse_time_stamps(content).size == 0


@pytest.mark.unit
def test_parse_time_stamps_declared_count_beyond_the_content_is_clamped():
    """Test that a count larger than the bytes present does not read past the buffer."""
    content = struct.pack("<ii", 999, 10) + struct.pack("<2d", 0.0, 600.0)

    assert parse_time_stamps(content).tolist() == [0.0, 600.0]


@pytest.mark.unit
def test_parse_attachment_directory_rejects_an_unknown_entry_schema():
    """Test that an unexpected schema raises instead of being read as schema A1."""
    body = struct.pack("<i", 1) + b"\x00" * 252
    body += struct.pack("<2s10sqi16s8s80s", b"XX", b"\x00" * 10, 0, 0, b"\x00" * 16, b"CZTIMS", b"TimeStamps")

    with pytest.raises(ValueError, match="schema"):
        parse_attachment_directory(body)


@pytest.mark.unit
def test_profile_czi_timing_measures_intervals_from_real_subblock_metadata(synthetic_czi: Path):
    """Test the whole CZI path end to end on a real file carrying real timestamps.

    Stacks start 610 and 630 s apart against a 600 s plan -- the drifting
    acquisition the profiler exists to expose. Each stack does take 20 s to
    acquire, but only its first subblock is read, so the durations report zero:
    the deliberate cost of not issuing a range request per subblock.
    """
    from bfs2.io.timelapse_timing import profile_czi_timing

    starts = {0: 0.0, 1: 610.0, 2: 1240.0}
    # Within a stack the four subblocks (2 Z x 2 C) span 20 s.
    within = {(0, 0): 0.0, (0, 1): 6.0, (1, 0): 13.0, (1, 1): 20.0}
    base = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
    _stamp_subblocks(
        synthetic_czi,
        {
            (t, z, c): (base + timedelta(seconds=starts[t] + within[z, c])).isoformat().replace("+00:00", "Z")
            for t in range(3)
            for z in range(2)
            for c in range(2)
        },
    )

    profile = profile_czi_timing(str(synthetic_czi))

    assert profile is not None
    assert (profile.num_timepoints, profile.num_z, profile.num_channels, profile.num_scenes) == (3, 2, 2, 1)
    assert [s.start_s for s in profile.stacks] == [0.0, 610.0, 1240.0]
    assert profile.intervals_s.tolist() == [610.0, 630.0]
    assert profile.durations_s.tolist() == [0.0, 0.0, 0.0], "one stamp per timepoint cannot time a stack"
    assert profile.nominal_interval_s is None, "the fixture declares no interval; none must be invented"


@pytest.mark.unit
def test_profile_czi_timing_without_timestamps_returns_none(synthetic_czi: Path):
    """Test that a CZI whose subblocks carry no timestamp profiles to nothing."""
    from bfs2.io.timelapse_timing import profile_czi_timing

    assert profile_czi_timing(str(synthetic_czi)) is None


@pytest.mark.unit
def test_profile_czi_timing_rejects_a_scene_not_in_the_file(synthetic_czi: Path):
    """Test that asking for an absent scene raises rather than profiling scene 0."""
    from bfs2.io.timelapse_timing import profile_czi_timing

    with pytest.raises(IndexError, match="Scene 3"):
        profile_czi_timing(str(synthetic_czi), scene=3)


@pytest.mark.unit
def test_scene_count_reads_a_czi(synthetic_czi: Path):
    """Test that the scene count comes from the subblock directory."""
    from bfs2.io.timelapse_timing import scene_count

    assert scene_count(str(synthetic_czi)) == 1


@pytest.mark.unit
def test_byte_source_reads_the_requested_window(tmp_path: Path):
    """Test that a local read returns exactly the bytes at the offset."""
    path = tmp_path / "bytes.bin"
    path.write_bytes(bytes(range(64)))

    with CZIByteSource(str(path)) as source:
        assert source.read(8, 4) == bytes([8, 9, 10, 11])
        assert source.read(0, 0) == b""


def _directory_bytes(entries: list[tuple[int, dict[str, int]]]) -> bytes:
    """Encode a ZISRAWDIRECTORY body: ``(file position, coordinates)`` per subblock."""
    out = struct.pack("<i", len(entries)) + b"\x00" * 124
    for file_position, coordinates in entries:
        out += struct.pack("<2siqiiBB4si", b"DV", 0, file_position, 0, 0, 0, 0, b"\x00" * 4, len(coordinates))
        for dimension, start in coordinates.items():
            out += struct.pack("<4siifi", dimension.encode("ascii"), start, 1, 0.0, 1)
    return out


@pytest.mark.unit
def test_parse_subblock_directory_reads_multi_scene_coordinates():
    """Test that each entry keeps its own dimension set, scenes included."""
    blocks = parse_subblock_directory(
        _directory_bytes(
            [
                (1000, {"X": 0, "Y": 0, "Z": 0, "C": 0, "T": 0, "S": 0}),
                (2000, {"X": 0, "Y": 0, "Z": 1, "C": 1, "T": 2, "S": 1}),
            ]
        )
    )

    assert [b.file_position for b in blocks] == [1000, 2000]
    assert blocks[1].coordinates == {"X": 0, "Y": 0, "Z": 1, "C": 1, "T": 2, "S": 1}
    assert blocks[1].entry_size == 32 + 6 * 20


@pytest.mark.unit
def test_parse_subblock_directory_rejects_an_unknown_entry_schema():
    """Test that an unexpected schema raises instead of being read as schema DV."""
    body = struct.pack("<i", 1) + b"\x00" * 124
    body += struct.pack("<2siqiiBB4si", b"XX", 0, 0, 0, 0, 0, 0, b"\x00" * 4, 0)

    with pytest.raises(ValueError, match="schema"):
        parse_subblock_directory(body)


@pytest.mark.unit
def test_czi_subblock_index_defaults_to_zero_for_absent_dimension():
    """Test that a file without a scene or time axis reads as scene 0 / timepoint 0."""
    block = CZISubBlock(file_position=0, entry_size=32, coordinates={"Z": 3})

    assert block.index("Z") == 3
    assert block.index("S") == 0
    assert block.index("T") == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # ZEN writes UTC with up to 7 fractional digits.
        ("2026-05-01T12:00:00.7891234Z", datetime(2026, 5, 1, 12, 0, 0, 789123, tzinfo=UTC)),
        ("2026-05-01T12:00:00Z", datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)),
        # No offset: read as UTC so differences never mix naive and aware operands.
        ("2026-05-01T12:00:00", datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)),
    ],
)
def test_parse_acquisition_time_reads_zen_timestamps(text: str, expected: datetime):
    """Test that the timestamp forms ZEN writes are all parsed as aware datetimes."""
    xml = f"<METADATA><Tags><AcquisitionTime>{text}</AcquisitionTime></Tags></METADATA>".encode()

    assert parse_acquisition_time(xml) == expected


@pytest.mark.unit
def test_parse_acquisition_time_handles_a_namespaced_tag():
    """Test that a namespaced document is not read as having no timestamp."""
    xml = (
        b'<METADATA xmlns="http://www.zeiss.com/2019/01/01"><Tags>'
        b"<AcquisitionTime>2026-05-01T12:00:00Z</AcquisitionTime></Tags></METADATA>"
    )

    assert parse_acquisition_time(xml) == datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)


@pytest.mark.unit
@pytest.mark.parametrize(
    "xml",
    [
        b"",
        b"   ",
        b"<METADATA><Tags><RetilingId>abc</RetilingId></Tags></METADATA>",  # what libCZI writes
        b"<METADATA><Tags><AcquisitionTime></AcquisitionTime></Tags></METADATA>",
        b"<METADATA><Tags><AcquisitionTime>not a time</AcquisitionTime></Tags></METADATA>",
        b"<METADATA><Tags>truncated",
    ],
)
def test_parse_acquisition_time_missing_or_unusable_returns_none(xml: bytes):
    """Test that anything but a readable timestamp reports none rather than a guess."""
    assert parse_acquisition_time(xml) is None


@pytest.mark.unit
def test_parse_nominal_interval_reads_the_increment_form():
    """Test that the T-dimension Interval/Increment is read as seconds."""
    xml = (
        b"<ImageDocument><Metadata><Information><Image><Dimensions><T><Positions>"
        b"<Interval><Start>0</Start><Increment>600</Increment></Interval>"
        b"</Positions></T></Dimensions></Image></Information></Metadata></ImageDocument>"
    )

    assert parse_nominal_interval_s(xml) == 600.0


@pytest.mark.unit
@pytest.mark.parametrize("unit", ["s", "ms", "min", ""])
def test_parse_nominal_interval_reads_the_timespan_value_as_seconds(unit: str):
    """Test that TimeSpan/Value is seconds whatever DefaultUnitFormat says.

    DefaultUnitFormat is a display preference, not the unit the value is stored
    in. Four cohort files declare Value=60 with DefaultUnitFormat=min alongside a
    T-dimension Increment of 60.0004 s, and measure 60.023 s between stacks; one
    declaring Value=600/min measures 600.23 s and is named "10min x 28".
    Converting by the unit reported those as 3600 s and 36000 s.
    """
    xml = (
        f"<ImageDocument><Metadata><Experiment><TimeSeriesSetup><Interval><TimeSpan>"
        f"<Value>600</Value><DefaultUnitFormat>{unit}</DefaultUnitFormat>"
        f"</TimeSpan></Interval></TimeSeriesSetup></Experiment></Metadata></ImageDocument>"
    ).encode()

    assert parse_nominal_interval_s(xml) == pytest.approx(600.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "xml",
    [
        b"",
        b"<ImageDocument><Metadata><Information><Image><SizeT>3</SizeT></Image></Information></Metadata></ImageDocument>",
        b"<ImageDocument><Metadata><Interval><Increment>not a number</Increment></Interval></Metadata>",
    ],
)
def test_parse_nominal_interval_absent_returns_none(xml: bytes):
    """Test that a file declaring no interval reports none instead of a default."""
    assert parse_nominal_interval_s(xml) is None


@pytest.mark.unit
def test_parse_nominal_interval_ignores_the_z_dimension_step():
    """Test that a file with only a Z interval reports none, not the Z step.

    A lattice file routinely declares no time interval and always declares a Z
    one. Reading whichever Interval element comes first returns that Z step -- a
    distance in micrometres -- as though it were seconds: it put a 0.145 s
    "interval" on 43 files of an 86-file LLS7 cohort and a negative one on 11
    more.
    """
    xml = (
        b"<ImageDocument><Metadata><Information><Image><Dimensions>"
        b"<Z><Positions><Interval><Increment>-0.4</Increment></Interval></Positions></Z>"
        b"</Dimensions></Image></Information></Metadata></ImageDocument>"
    )

    assert parse_nominal_interval_s(xml) is None


@pytest.mark.unit
def test_parse_nominal_interval_reads_t_even_when_z_precedes_it():
    """Test that the T interval is found when a Z interval comes first in the document."""
    xml = (
        b"<ImageDocument><Metadata><Information><Image><Dimensions>"
        b"<Z><Positions><Interval><Increment>-0.2</Increment></Interval></Positions></Z>"
        b"<T><Positions><Interval><Increment>60.008</Increment></Interval></Positions></T>"
        b"</Dimensions></Image></Information></Metadata></ImageDocument>"
    )

    assert parse_nominal_interval_s(xml) == pytest.approx(60.008)


@pytest.mark.unit
def test_parse_nominal_interval_rejects_a_non_positive_duration():
    """Test that a negative or zero declared interval is refused rather than reported."""
    negative = (
        b"<ImageDocument><Metadata><Information><Image><Dimensions><T><Positions>"
        b"<Interval><Increment>-0.3</Increment></Interval>"
        b"</Positions></T></Dimensions></Image></Information></Metadata></ImageDocument>"
    )
    zero = (
        b"<ImageDocument><Metadata><Experiment><TimeSeriesSetup><Interval><TimeSpan>"
        b"<Value>0</Value><DefaultUnitFormat>s</DefaultUnitFormat>"
        b"</TimeSpan></Interval></TimeSeriesSetup></Experiment></Metadata></ImageDocument>"
    )

    assert parse_nominal_interval_s(negative) is None
    assert parse_nominal_interval_s(zero) is None


@pytest.mark.unit
def test_parse_nominal_interval_ignores_the_run_duration_and_mode_placeholders():
    """Test that only TimeSeriesSetup/Interval/TimeSpan is read, not its siblings.

    The setup block also carries Duration (the run's total length) and a Manual
    TimeSpan under each of StartMode, StopMode and the Pause modes. Reading
    whichever TimeSpan came first reported a 900 min run duration as a 54000 s
    interval on 29 files of an 86-file LLS7 cohort whose stacks were seconds
    apart, and a 0.001 ms mode placeholder on 14 more.
    """
    xml = (
        b"<ImageDocument><Metadata><Experiment><ExperimentBlocks><AcquisitionBlock>"
        b"<SubDimensionSetups><TimeSeriesSetup>"
        b"<Duration><TimeSpan><Value>900</Value><DefaultUnitFormat>min</DefaultUnitFormat></TimeSpan></Duration>"
        b"<Interval><TimeSpan><Value>7.5</Value><DefaultUnitFormat>s</DefaultUnitFormat></TimeSpan></Interval>"
        b"<StartMode><Manual><TimeSpan><Value>0.001</Value>"
        b"<DefaultUnitFormat>ms</DefaultUnitFormat></TimeSpan></Manual></StartMode>"
        b"</TimeSeriesSetup></SubDimensionSetups></AcquisitionBlock></ExperimentBlocks>"
        b"</Experiment></Metadata></ImageDocument>"
    )

    assert parse_nominal_interval_s(xml) == pytest.approx(7.5)


@pytest.mark.unit
def test_parse_nominal_interval_zero_interval_does_not_fall_through_to_a_placeholder():
    """Test that "as fast as possible" reports none rather than the next TimeSpan.

    A zero interval is ZEN's as-fast-as-possible mode: no requested cadence. It
    must not send the search on to the 0.001 ms mode placeholders, which report
    as an interval of a millionth of a second.
    """
    xml = (
        b"<ImageDocument><Metadata><Experiment><ExperimentBlocks><AcquisitionBlock>"
        b"<SubDimensionSetups><TimeSeriesSetup>"
        b"<Interval><TimeSpan><Value>0</Value><DefaultUnitFormat>s</DefaultUnitFormat></TimeSpan></Interval>"
        b"<StartMode><Manual><TimeSpan><Value>0.001</Value>"
        b"<DefaultUnitFormat>ms</DefaultUnitFormat></TimeSpan></Manual></StartMode>"
        b"</TimeSeriesSetup></SubDimensionSetups></AcquisitionBlock></ExperimentBlocks>"
        b"</Experiment></Metadata></ImageDocument>"
    )

    assert parse_nominal_interval_s(xml) is None
