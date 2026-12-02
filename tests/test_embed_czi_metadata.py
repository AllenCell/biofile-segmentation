"""Tests for ``scripts/embed_czi_metadata_in_tiffs.py``.

The script repairs externally stitched lattice OME-TIFFs, which arrive carrying
geometry and nothing else. Every assertion here is anchored to the real dataset
that motivated it: 200 files named ``stitched_TP<n>_stitched.ome.tif``, two
channels (TL, EGFP), voxel 0.14499 um isotropic, and a run configured for 300 s
that actually held 309.5 s.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from embed_czi_metadata_in_tiffs import (  # noqa: E402
    CziSource,
    TimelapseTiming,
    build_ome_xml,
    build_provenance_map,
    build_timelapse_timing,
    discover_timepoint_tiffs,
    parse_channel_extras,
    parse_iso_datetime,
    parse_timepoint,
    patch_ome_xml,
    read_existing_ome_xml,
    resolve_backup_dir,
)

from bfs2.io.czi_channel_metadata import (  # noqa: E402
    CZIAcquisitionMetadata,
    CZIChannelMetadata,
    CZIObjectiveMetadata,
)

STITCHED_NAME = "stitched_TP100_stitched.ome.tif"
DEFAULT_REGEX = r"TP(?P<T>\d+)"


# ---------------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (STITCHED_NAME, 100),
        ("stitched_TP299_stitched.ome.tif", 299),
        ("stitched_TP0_stitched.ome.tif", 0),
        ("no_timepoint_here.ome.tif", None),
        ("stitched_TPxyz_stitched.ome.tif", None),
    ],
)
def test_parse_timepoint_reads_the_tp_token(name, expected):
    """Test that the timepoint index is read from a TP token, or None when absent."""
    assert parse_timepoint(name, DEFAULT_REGEX) == expected


@pytest.mark.unit
def test_discover_timepoint_tiffs_orders_by_timepoint_not_filename(tmp_path):
    """Test that files are returned in timepoint order.

    Lexicographic order puts TP1000 before TP99, so sorting by name would build
    the time axis wrong on any run that crosses a digit boundary.
    """
    for tp in (99, 100, 1000):
        (tmp_path / f"stitched_TP{tp}_stitched.ome.tif").touch()

    found = discover_timepoint_tiffs(tmp_path, DEFAULT_REGEX)

    assert [t.timepoint for t in found] == [99, 100, 1000]


@pytest.mark.unit
def test_discover_timepoint_tiffs_refuses_a_folder_nothing_matches(tmp_path):
    """Test that a folder no filename matches raises instead of yielding one timepoint.

    This is the failure that mattered: BFS2's own TIFF-folder scan kept the
    unmatched files and reported a 200-timepoint series as a single timepoint.
    """
    (tmp_path / "frame_0001.tif").touch()
    (tmp_path / "frame_0002.tif").touch()

    with pytest.raises(ValueError, match="None of the 2 TIFF files"):
        discover_timepoint_tiffs(tmp_path, DEFAULT_REGEX)


@pytest.mark.unit
def test_discover_timepoint_tiffs_refuses_duplicate_timepoints(tmp_path):
    """Test that two files claiming one timepoint raise rather than silently dropping one."""
    (tmp_path / "a_TP100_x.tif").touch()
    (tmp_path / "b_TP100_y.tif").touch()

    with pytest.raises(ValueError, match="claim timepoint 100"):
        discover_timepoint_tiffs(tmp_path, DEFAULT_REGEX)


@pytest.mark.unit
def test_discover_timepoint_tiffs_requires_a_named_t_group(tmp_path):
    """Test that a regex without a ``T`` group is refused up front."""
    (tmp_path / STITCHED_NAME).touch()

    with pytest.raises(ValueError, match="named group 'T'"):
        discover_timepoint_tiffs(tmp_path, r"TP(\d+)")


@pytest.mark.unit
def test_discover_timepoint_tiffs_refuses_an_empty_folder(tmp_path):
    """Test that a folder holding no TIFFs raises."""
    with pytest.raises(ValueError, match="No TIFF files"):
        discover_timepoint_tiffs(tmp_path, DEFAULT_REGEX)


# ---------------------------------------------------------------------------
# Timestamps
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # The exact shape ZEN writes: trailing Z, seven fractional digits.
        ("2026-06-27T00:01:56.6903685Z", datetime(2026, 6, 27, 0, 1, 56, 690368, tzinfo=UTC)),
        ("2026-06-27T00:01:56Z", datetime(2026, 6, 27, 0, 1, 56, tzinfo=UTC)),
        ("", None),
        ("not a timestamp", None),
    ],
)
def test_parse_iso_datetime_handles_zen_timestamps(text, expected):
    """Test that ZEN's trailing ``Z`` and 7-digit fractional seconds both parse."""
    assert parse_iso_datetime(text) == expected


@pytest.mark.unit
def test_parse_iso_datetime_keeps_the_offset_form():
    """Test that an explicit UTC offset is preserved as the same instant."""
    parsed = parse_iso_datetime("2026-06-27T10:09:58.6455678-07:00")

    assert parsed is not None
    assert parsed.astimezone(UTC) == datetime(2026, 6, 27, 17, 9, 58, 645567, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Timing statistics
# ---------------------------------------------------------------------------


def _times(*offsets_s: float) -> dict[int, datetime]:
    """Build a timepoint -> datetime map from second offsets, starting at TP100."""
    start = datetime(2026, 6, 27, 0, 1, 56, tzinfo=UTC)
    return {100 + i: start + timedelta(seconds=off) for i, off in enumerate(offsets_s)}


@pytest.mark.unit
def test_build_timelapse_timing_measures_the_real_cadence():
    """Test that intervals, deltas and spread come from the measured clocks."""
    timing = build_timelapse_timing(_times(0.0, 300.0, 610.0, 900.0))

    assert timing.delta_t_s == {100: 0.0, 101: 300.0, 102: 610.0, 103: 900.0}
    assert timing.mean_interval_s == pytest.approx(300.0)
    assert timing.median_interval_s == pytest.approx(300.0)
    assert timing.min_interval_s == pytest.approx(290.0)
    assert timing.max_interval_s == pytest.approx(310.0)
    assert timing.stdev_interval_s == pytest.approx(8.16496, rel=1e-4)
    assert timing.start == datetime(2026, 6, 27, 0, 1, 56, tzinfo=UTC)


@pytest.mark.unit
def test_build_timelapse_timing_divides_by_the_gap_over_a_missing_timepoint():
    """Test that a missing raw CZI does not report a double-length interval."""
    times = _times(0.0, 300.0, 600.0, 900.0)
    del times[102]

    timing = build_timelapse_timing(times)

    assert timing.delta_t_s == {100: 0.0, 101: 300.0, 103: 900.0}
    assert timing.mean_interval_s == pytest.approx(300.0)
    assert timing.max_interval_s == pytest.approx(300.0)
    assert timing.stdev_interval_s == pytest.approx(0.0)


@pytest.mark.unit
def test_build_timelapse_timing_reports_no_interval_for_a_single_timepoint():
    """Test that one clock yields None statistics, never a fabricated zero interval.

    A zero here would be written to ``TimeIncrement`` and silently define the
    time axis of every downstream analysis.
    """
    timing = build_timelapse_timing(_times(0.0))

    assert timing.delta_t_s == {100: 0.0}
    assert timing.mean_interval_s is None
    assert timing.median_interval_s is None
    assert timing.stdev_interval_s is None


@pytest.mark.unit
def test_build_timelapse_timing_handles_no_clocks_at_all():
    """Test that an empty clock map degrades to an empty timing record."""
    timing = build_timelapse_timing({})

    assert timing.start is None
    assert timing.delta_t_s == {}
    assert timing.mean_interval_s is None


# ---------------------------------------------------------------------------
# CZI channel extras
# ---------------------------------------------------------------------------

_CHANNEL_XML = """<Metadata>
  <Information><Image><Dimensions><Channels>
    <Channel Name="TL">
      <AcquisitionMode>LatticeLightsheet</AcquisitionMode>
      <Color>#FFD3D3D3</Color>
      <ContrastMethod>Fluorescence</ContrastMethod>
      <DetectionWavelength><Ranges>575-618,659-720</Ranges></DetectionWavelength>
      <DetectorSettings><Detector Id="Detector:LLS1"/></DetectorSettings>
      <IlluminationType>Epifluorescence</IlluminationType>
      <LightSourcesSettings><LightSourceSettings>
        <Transmission>0.04</Transmission><Wavelength>488</Wavelength>
      </LightSourceSettings></LightSourcesSettings>
      <SPIMIlluminationSettings>
        <BeamType>Sinc3 100x1800</BeamType><NALightSheet>0.05</NALightSheet>
      </SPIMIlluminationSettings>
    </Channel>
    <Channel Name="EGFP"><Color>#FF009933</Color></Channel>
  </Channels></Dimensions></Image></Information>
</Metadata>"""


@pytest.mark.unit
def test_parse_channel_extras_reads_the_lightsheet_fields():
    """Test that colour, detector, beam and lightsheet NA are read per channel."""
    extras = parse_channel_extras(_CHANNEL_XML)

    assert extras[0].color == "#FFD3D3D3"
    assert extras[0].acquisition_mode == "LatticeLightsheet"
    assert extras[0].illumination_type == "Epifluorescence"
    assert extras[0].detector_id == "Detector:LLS1"
    assert extras[0].laser_wavelength_nm == 488.0
    assert extras[0].laser_attenuation == 0.04
    assert extras[0].na_light_sheet == 0.05
    assert extras[0].beam_type == "Sinc3 100x1800"
    assert extras[0].detection_ranges == "575-618,659-720"
    # A channel carrying only a colour leaves everything else None, not "".
    assert extras[1].color == "#FF009933"
    assert extras[1].detector_id is None
    assert extras[1].na_light_sheet is None


@pytest.mark.unit
def test_parse_channel_extras_survives_unparseable_xml():
    """Test that malformed XML yields no extras rather than raising mid-run."""
    assert parse_channel_extras("<not<valid>") == {}


# ---------------------------------------------------------------------------
# OME-XML construction
# ---------------------------------------------------------------------------

#: What the stitcher (tifffile) leaves behind: geometry, and nothing else.
STITCHER_OME_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" '
    'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
    'UUID="urn:uuid:ce1e2929-a8b0-11f1-bb7f-70d823aff6bc" Creator="tifffile.py 2026.3.3">'
    '<Image ID="Image:0" Name="Image0">'
    '<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" '
    'SizeX="1426" SizeY="1400" SizeZ="951" SizeC="2" SizeT="1" '
    'PhysicalSizeX="0.14499219272808386" PhysicalSizeXUnit="µm" '
    'PhysicalSizeY="0.14499219272808386" PhysicalSizeYUnit="µm" '
    'PhysicalSizeZ="0.14499219272808386" PhysicalSizeZUnit="µm">'
    '<Channel ID="Channel:0:0" SamplesPerPixel="1"><LightPath/></Channel>'
    '<Channel ID="Channel:0:1" SamplesPerPixel="1"><LightPath/></Channel>'
    '<TiffData IFD="0" PlaneCount="1902"/>'
    "</Pixels></Image></OME>"
)


@pytest.fixture
def lattice_source() -> CziSource:
    """A :class:`CziSource` matching the real lattice acquisition."""
    return CziSource(
        path=Path("/data/experiment_tp100-299.czi"),
        voxel_x_um=0.14499219272808386,
        voxel_y_um=0.14499219272808386,
        voxel_z_um=0.14499219272808386,
        acquisition=CZIAcquisitionMetadata(
            channels=[
                CZIChannelMetadata(
                    index=0,
                    label="TL",
                    excitation_wavelength=488.0,
                    emission_wavelength=597.0,
                    exposure_time_ms=10.0,
                ),
                CZIChannelMetadata(
                    index=1,
                    label="EGFP",
                    excitation_wavelength=488.0,
                    emission_wavelength=524.0,
                    exposure_time_ms=10.0,
                ),
            ],
        ),
        channel_extras=parse_channel_extras(_CHANNEL_XML),
        objective=CZIObjectiveMetadata(
            id="Objective:0",
            name="Objective Observation",
            model="Objective Observation",
            nominal_magnification=44.83,
            lens_na=1.0,
            immersion="Water",
            refractive_index=1.33,
            working_distance_um=280.0,
        ),
        microscope="Lattice Lightsheet",
    )


@pytest.fixture
def lattice_timing() -> TimelapseTiming:
    """Timing matching the measured run: ~309.5 s mean over three timepoints."""
    return build_timelapse_timing(_times(0.0, 299.8, 609.3))


def _pixels(xml: str):
    """Return the ``Pixels`` element of an OME-XML string."""
    from xml.etree import ElementTree

    root = ElementTree.fromstring(xml)
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] == "Pixels":
            return element
    raise AssertionError("no Pixels element")


@pytest.mark.unit
def test_build_ome_xml_preserves_the_geometry_it_was_given(lattice_source, lattice_timing):
    """Test that sizes, pixel type, dimension order and TiffData are carried through.

    Geometry belongs to the stitched file, not the CZI: the stitch changed X and
    Y, so recomputing them from the CZI would describe the wrong image.
    """
    xml = build_ome_xml(STITCHER_OME_XML, lattice_source, lattice_timing, timepoint=101)
    pixels = _pixels(xml)

    assert pixels.attrib["SizeX"] == "1426"
    assert pixels.attrib["SizeY"] == "1400"
    assert pixels.attrib["SizeZ"] == "951"
    assert pixels.attrib["SizeC"] == "2"
    assert pixels.attrib["SizeT"] == "1"
    assert pixels.attrib["Type"] == "uint16"
    assert pixels.attrib["DimensionOrder"] == "XYZCT"
    tiff_data = [e for e in pixels if e.tag.endswith("TiffData")]
    assert len(tiff_data) == 1
    assert tiff_data[0].attrib["PlaneCount"] == "1902"


@pytest.mark.unit
def test_build_ome_xml_writes_the_mean_interval_and_this_timepoints_delta(lattice_source, lattice_timing):
    """Test that TimeIncrement is the series mean while DeltaT is this timepoint's real offset."""
    xml = build_ome_xml(STITCHER_OME_XML, lattice_source, lattice_timing, timepoint=101)
    pixels = _pixels(xml)

    assert float(pixels.attrib["TimeIncrement"]) == pytest.approx(304.65, abs=0.01)
    assert pixels.attrib["TimeIncrementUnit"] == "s"

    planes = [e for e in pixels if e.tag.endswith("Plane")]
    assert len(planes) == 2  # one per channel, at TheZ=0
    assert {p.attrib["TheC"] for p in planes} == {"0", "1"}
    for plane in planes:
        assert plane.attrib["TheZ"] == "0"
        assert plane.attrib["TheT"] == "0"
        assert float(plane.attrib["DeltaT"]) == pytest.approx(299.8)
        assert plane.attrib["DeltaTUnit"] == "s"
        assert float(plane.attrib["ExposureTime"]) == pytest.approx(10.0)
        assert plane.attrib["ExposureTimeUnit"] == "ms"


@pytest.mark.unit
def test_build_ome_xml_names_the_channels(lattice_source, lattice_timing):
    """Test that the CZI channel names replace the stitcher's anonymous channels."""
    xml = build_ome_xml(STITCHER_OME_XML, lattice_source, lattice_timing, timepoint=100)
    channels = [e for e in _pixels(xml) if e.tag.endswith("Channel")]

    assert [c.attrib["Name"] for c in channels] == ["TL", "EGFP"]
    assert channels[0].attrib["EmissionWavelength"] == "597.0"
    assert channels[1].attrib["EmissionWavelength"] == "524.0"


@pytest.mark.unit
def test_build_ome_xml_is_pure_ascii(lattice_source, lattice_timing):
    """Test that the result fits a 7-bit TIFF ASCII tag while still meaning micrometres.

    ``PhysicalSizeXUnit`` is the micro sign; a TIFF ASCII tag cannot hold it
    literally, so it has to survive as a numeric character reference.
    """
    xml = build_ome_xml(STITCHER_OME_XML, lattice_source, lattice_timing, timepoint=100)

    xml.encode("ascii")  # raises if any character escaped the conversion
    assert "&#181;m" in xml
    assert _pixels(xml).attrib["PhysicalSizeXUnit"] == "µm"


@pytest.mark.unit
def test_build_ome_xml_omits_timing_when_no_clocks_were_read(lattice_source):
    """Test that a run without raw CZIs writes no TimeIncrement and no DeltaT.

    Writing a placeholder interval would be indistinguishable from a measured
    one, and every downstream time axis would inherit it.
    """
    empty = build_timelapse_timing({})

    xml = build_ome_xml(STITCHER_OME_XML, lattice_source, empty, timepoint=100)
    pixels = _pixels(xml)

    assert "TimeIncrement" not in pixels.attrib
    for plane in (e for e in pixels if e.tag.endswith("Plane")):
        assert "DeltaT" not in plane.attrib


@pytest.mark.unit
def test_build_ome_xml_records_the_detection_objective(lattice_source, lattice_timing):
    """Test that the objective and its settings reach the OME Instrument block."""
    from xml.etree import ElementTree

    xml = build_ome_xml(STITCHER_OME_XML, lattice_source, lattice_timing, timepoint=100)
    root = ElementTree.fromstring(xml)
    objective = next(e for e in root.iter() if e.tag.endswith("Objective"))

    assert objective.attrib["NominalMagnification"] == "44.83"
    assert objective.attrib["LensNA"] == "1.0"
    assert objective.attrib["Immersion"] == "Water"

    settings = next(e for e in root.iter() if e.tag.endswith("ObjectiveSettings"))
    assert settings.attrib["RefractiveIndex"] == "1.33"


@pytest.mark.unit
def test_build_provenance_map_keeps_the_zen_vocabulary_ome_cannot_express(lattice_source, lattice_timing):
    """Test that LatticeLightsheet, beam type and lightsheet NA survive the OME round trip.

    OME 2016-06 has no AcquisitionMode for a lattice and no attribute at all for
    beam shape, so the Channel records ``Other``; without the annotation the
    acquisition mode would simply be gone.
    """
    pairs = build_provenance_map(lattice_source, lattice_timing, timepoint=101, raw_czi=Path("/data/raw_TP101.czi"))

    assert pairs["Channel0.ZenAcquisitionMode"] == "LatticeLightsheet"
    assert pairs["Channel0.BeamType"] == "Sinc3 100x1800"
    assert pairs["Channel0.NALightSheet"] == "0.05"
    assert pairs["Channel0.DetectionWavelengthRanges"] == "575-618,659-720"
    assert pairs["TimingSourceCZI"] == str(Path("/data/raw_TP101.czi"))
    assert pairs["TimepointIndex"] == "101"
    assert pairs["DeltaTReference"] == "seconds since SeriesStartTime"
    assert pairs["MeasuredIntervalCount"] == "2"


@pytest.mark.unit
def test_build_provenance_map_omits_timing_keys_without_measurements(lattice_source):
    """Test that no interval statistics are claimed when nothing was measured."""
    pairs = build_provenance_map(lattice_source, build_timelapse_timing({}), timepoint=100, raw_czi=None)

    assert "MeasuredIntervalMeanSeconds" not in pairs
    assert "SeriesStartTime" not in pairs
    assert "TimingSourceCZI" not in pairs
    assert pairs["SourceCZI"] == str(lattice_source.path)


# ---------------------------------------------------------------------------
# Patching a real TIFF
# ---------------------------------------------------------------------------


def _write_stitched_like_tiff(path: Path) -> np.ndarray:
    """Write a small BigTIFF shaped like a stitched timepoint, and return its pixels."""
    import tifffile

    rng = np.random.default_rng(0)
    data = rng.integers(0, 4096, size=(2, 3, 16, 20), dtype=np.uint16)  # CZYX
    tifffile.imwrite(
        path,
        data,
        bigtiff=True,
        photometric="minisblack",
        metadata={"axes": "CZYX"},
        ome=True,
    )
    return data


@pytest.mark.unit
def test_patch_ome_xml_replaces_the_description_without_touching_pixels(tmp_path):
    """Test that a longer OME-XML is appended and the image data survives byte-exact.

    This is the whole premise of patching in place: a 3.8 GB timepoint must cost
    a few KB, not a rewrite.
    """
    import tifffile

    path = tmp_path / "stitched_TP100_stitched.ome.tif"
    original = _write_stitched_like_tiff(path)
    size_before = path.stat().st_size

    replacement = '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">' + "<!--" + "x" * 4000 + "--></OME>"
    patch_ome_xml(path, replacement)

    assert read_existing_ome_xml(path).startswith("<OME")
    assert "x" * 4000 in read_existing_ome_xml(path)
    # Grew by roughly the new value, not by the size of the image data.
    assert size_before < path.stat().st_size < size_before + 2 * len(replacement)
    # Reshaped, not re-compared loosely: the replacement is not OME-XML, so
    # tifffile no longer recovers the CZYX series shape from it. The pixel bytes
    # are what must be untouched, and they are.
    with tifffile.TiffFile(path) as tif:
        assert np.array_equal(tif.series[0].asarray().reshape(original.shape), original)


@pytest.mark.unit
def test_patch_ome_xml_saves_the_previous_description_first(tmp_path):
    """Test that the old OME-XML is written to the backup before the tag is touched."""
    path = tmp_path / "stitched_TP100_stitched.ome.tif"
    _write_stitched_like_tiff(path)
    previous = read_existing_ome_xml(path)
    backup = tmp_path / "backup" / "stitched_TP100.ome.xml"

    patch_ome_xml(path, "<OME/>", backup)

    assert backup.read_text(encoding="utf-8") == previous
    assert read_existing_ome_xml(path) == "<OME/>"


@pytest.mark.unit
def test_build_ome_xml_output_is_readable_by_the_bfs2_tiff_folder_reader(tmp_path, lattice_source, lattice_timing):
    """Test that BFS2's own readers recover voxel size, interval and channel names.

    The point of the whole script is that ``bfs2.io.tiff_folder`` can read what
    it writes; asserting on the XML alone would not prove that.
    """
    from bfs2.io.tiff_folder import (
        read_tiff_channel_names,
        read_tiff_time_interval_ms,
        read_tiff_voxel_sizes,
    )

    path = tmp_path / "stitched_TP101_stitched.ome.tif"
    _write_stitched_like_tiff(path)
    xml = build_ome_xml(read_existing_ome_xml(path), lattice_source, lattice_timing, timepoint=101)
    patch_ome_xml(path, xml)

    voxel = read_tiff_voxel_sizes(path)
    assert voxel["source"] == "ome_xml"
    assert voxel["x"] == pytest.approx(0.14499219272808386)
    assert voxel["z"] == pytest.approx(0.14499219272808386)
    assert read_tiff_time_interval_ms(path) == pytest.approx(304650.0, abs=10.0)
    assert read_tiff_channel_names(path, 2) == ["TL", "EGFP"]


@pytest.mark.unit
def test_patch_ome_xml_never_overwrites_an_existing_backup(tmp_path):
    """Test that a second --apply keeps the original XML, not the one we wrote.

    Re-running the script over an already-patched folder would otherwise replace
    the backup with the script's own output, destroying the only copy of what the
    stitcher originally wrote.
    """
    path = tmp_path / "stitched_TP100_stitched.ome.tif"
    _write_stitched_like_tiff(path)
    original = read_existing_ome_xml(path)
    backup = tmp_path / "backup.ome.xml"

    patch_ome_xml(path, "<OME>first</OME>", backup)
    patch_ome_xml(path, "<OME>second</OME>", backup)

    assert backup.read_text(encoding="utf-8") == original
    assert read_existing_ome_xml(path) == "<OME>second</OME>"


@pytest.mark.unit
def test_backup_lands_beside_the_patched_copy_when_out_dir_is_used(tmp_path):
    """Test that --out-dir keeps the backup out of the source folder.

    The default was always `<tiff-dir>/.ome_xml_backup`, so `--out-dir` -- whose
    help text promises to leave the source untouched -- still created a directory
    and wrote a file inside `--tiff-dir`. On the read-only network share these
    stitched exports normally live on, that is a PermissionError.
    """
    tiff_dir = tmp_path / "stitched"
    out_dir = tmp_path / "patched"

    assert resolve_backup_dir(None, out_dir, tiff_dir) == out_dir / ".ome_xml_backup"


@pytest.mark.unit
def test_backup_defaults_beside_the_source_when_patching_in_place(tmp_path):
    """Test that without --out-dir the backup stays next to the files patched."""
    tiff_dir = tmp_path / "stitched"

    assert resolve_backup_dir(None, None, tiff_dir) == tiff_dir / ".ome_xml_backup"


@pytest.mark.unit
def test_an_explicit_backup_dir_wins_over_both(tmp_path):
    """Test that --backup-dir is never second-guessed."""
    chosen = tmp_path / "elsewhere"

    assert resolve_backup_dir(chosen, tmp_path / "out", tmp_path / "in") == chosen
