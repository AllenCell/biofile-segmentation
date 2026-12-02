#!/usr/bin/env python3
"""Embed ZEN/CZI acquisition metadata into externally stitched OME-TIFFs.

Why this exists
---------------
Lattice volumes stitched outside ZEN come back as one OME-TIFF per timepoint
carrying geometry and nothing else: ``SizeX/Y/Z/C``, ``PhysicalSize*`` and a
``TiffData`` block. Everything ZEN knew — channel names, objective, detectors,
illumination, and above all *when each timepoint was acquired* — stays behind in
the CZI. BFS2 then reads ``Channel_0``/``Channel_1`` and has no time axis at all.

This script reads the parent CZI, reads the acquisition clock out of the raw
per-timepoint CZIs, and rewrites each TIFF's OME-XML in place so BFS2 (and Fiji,
and anything else that speaks OME) sees the full acquisition.

Where the timing comes from
---------------------------
The *concatenated* CZI is not a timing source. Its ``TimeSeriesSetup`` is
``IsActivated="false"`` with ``Interval/TimeSpan = 0`` (ZEN's "as fast as
possible"), its ``TimeStamps`` (``CZTIMS``) attachment holds a single stamp, and
its subblocks carry no ``METADATA/Tags/AcquisitionTime`` — ``bfs profile-timing``
reports nothing for it.

The *raw per-timepoint* CZIs do carry the clock, in
``Information/Image/AcquisitionDateAndTime``. Reading one file header per
timepoint (a few hundred KB each, no pixel data) reconstructs the real cadence.
That distinction matters: on the dataset this was written for the configured
interval was 300 s and the run actually held 309.5 s ± 7.1 s for all 199
intervals, so the nominal value would have been 3.2% wrong everywhere.

What lands in the OME-XML
-------------------------
Per file, preserving the geometry already in the file and never inventing it:

``Pixels/@PhysicalSizeX/Y/Z``   voxel size from the CZI ``Scaling/Items``
``Pixels/@TimeIncrement``       the mean measured interval across the series
``Plane/@DeltaT``               the real elapsed time of *this* timepoint
``Plane/@ExposureTime``         per-channel exposure
``Image/@AcquisitionDate``      this timepoint's wall clock
``Channel/@Name`` + wavelengths, colour, acquisition mode, detector, laser
``Instrument``                  microscope, detection objective, detectors, laser
``MapAnnotation``               provenance back to the CZIs and the measured cadence

``DeltaT`` is seconds since the *first* timepoint of the series, not since the
file's own ``AcquisitionDate`` — OME defines it as time since the beginning of
the experiment, and the series start is recorded in the provenance annotation so
the anchor is explicit rather than assumed.

Each file keeps ``SizeT="1"``. A single Plane per channel (at ``TheZ=0``) carries
the timing: Plane is optional and sparse in the OME schema, and one entry per
(Z, C) would be 1902 elements per file to say the same thing.

How the write works
-------------------
``TiffTag.overwrite`` appends the new OME-XML to the end of the file and repoints
the ``ImageDescription`` offset. No pixel data is read or rewritten, so a 3.8 GB
file costs a few KB of I/O. The previous XML is saved to ``--backup-dir`` first.

Nothing is written without ``--apply``; the default is a dry run that reports
what would change. ``--out-dir`` copies each TIFF and patches the copy instead,
for rehearsing against a scratch disk.

Examples
--------
Dry run against the network folder (reads only)::

    python scripts/embed_czi_metadata_in_tiffs.py \\
        --tiff-dir "//allen/.../deskewed/100-299/stitched" \\
        --czi      "//allen/.../concatenated/..._tp100-299.czi" \\
        --raw-czi-dir "//allen/.../2026-06-26_17-01-54"

Rehearse on a local disk, one timepoint::

    ... --limit 1 --out-dir F:/scratch --apply

Patch the originals::

    ... --apply --backup-dir F:/scratch/ome_xml_backup
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

# Run from a checkout without installing: the repo root holds ``bfs2``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bfs2.io.czi_channel_metadata import (  # noqa: E402
    CZIAcquisitionMetadata,
    CZIObjectiveMetadata,
    parse_czi_xml_metadata,
    select_detection_objective,
)

# Voxel sizes come from the reader's own CZI ``Scaling/Items`` parser rather than
# a second copy here: one spelling of "how big is a voxel in this CZI" is what
# keeps the GUI, the OME-Zarr writer and this script agreeing.
from bfs2.io.czi_reader import _parse_czi_pixel_sizes  # noqa: E402
from bfs2.io.czi_timing import CZIByteSource, read_file_metadata_xml  # noqa: E402

logger = logging.getLogger("embed_czi_metadata")

#: Bumped whenever the emitted OME-XML changes shape, so a file's provenance
#: annotation says which version of this script wrote it.
SCRIPT_VERSION = "1.0"

#: Namespace for the provenance MapAnnotation. Readers that don't know it ignore
#: the annotation; BFS2 and a human reading the XML can both find it.
PROVENANCE_NAMESPACE = "https://github.com/AllenCell/biofile-segmentation/ome/czi-provenance"

#: Pulls the timepoint index out of a stitched TIFF filename. The default matches
#: ``stitched_TP100_stitched.ome.tif``.
DEFAULT_TIMEPOINT_REGEX = r"TP(?P<T>\d+)"

#: Locates the raw CZI whose header carries a timepoint's acquisition clock.
#: ``{tp}`` is the timepoint index; the trailing ``10`` is the first tile of the
#: z-tiled acquisition and the ``*`` absorbs the stage-offset suffix
#: (``_0.000um``). Adjust per dataset — the tile numbering is not universal.
DEFAULT_RAW_CZI_GLOB = "volumestack_position01_TP{tp:03d}10_*.czi"

#: Concurrent header reads. Each is one small range read on a network share, so
#: latency rather than bandwidth sets the pace.
DEFAULT_READ_WORKERS = 16


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimepointTiff:
    """One stitched TIFF and the timepoint index parsed from its filename."""

    path: Path
    timepoint: int


@dataclass
class ChannelExtras:
    """Per-channel acquisition detail beyond what :class:`CZIChannelMetadata` holds.

    Read from the same ``Information/Image/Dimensions/Channels/Channel`` nodes,
    keyed by channel index, and merged in by :func:`build_ome_xml`. Deliberately
    *not* a second channel dataclass: the name, wavelengths and exposure still
    come from the canonical parser.

    The last three fields have no OME attribute at all — a lightsheet's beam
    shape and NA are outside the 2016-06 vocabulary — so they are recorded in the
    provenance annotation rather than dropped.
    """

    color: str | None = None
    acquisition_mode: str | None = None
    contrast_method: str | None = None
    illumination_type: str | None = None
    detector_id: str | None = None
    laser_wavelength_nm: float | None = None
    laser_attenuation: float | None = None
    na_light_sheet: float | None = None
    beam_type: str | None = None
    detection_ranges: str | None = None


@dataclass
class CziSource:
    """Everything read out of the parent CZI, once, for the whole series."""

    path: Path
    voxel_x_um: float | None
    voxel_y_um: float | None
    voxel_z_um: float | None
    acquisition: CZIAcquisitionMetadata
    channel_extras: dict[int, ChannelExtras] = field(default_factory=dict)
    objective: CZIObjectiveMetadata | None = None
    microscope: str | None = None


@dataclass
class TimelapseTiming:
    """Measured acquisition clock for the series.

    ``delta_t_s`` is seconds since the first timepoint, which is what
    ``Plane/@DeltaT`` records. ``mean_interval_s`` is what ``TimeIncrement``
    records; the spread fields exist so the provenance annotation can say how
    steady the cadence actually was.
    """

    times: dict[int, datetime]
    delta_t_s: dict[int, float]
    mean_interval_s: float | None
    median_interval_s: float | None
    min_interval_s: float | None
    max_interval_s: float | None
    stdev_interval_s: float | None

    @property
    def start(self) -> datetime | None:
        """Acquisition time of the earliest timepoint, or ``None`` if empty."""
        if not self.times:
            return None
        return self.times[min(self.times)]


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def parse_timepoint(name: str, regex: str) -> int | None:
    """Return the timepoint index in ``name``, or ``None`` when it has none.

    ``regex`` must carry a ``T`` named group. A filename that does not match, or
    whose ``T`` group is not digits, yields ``None`` so the caller can refuse the
    folder rather than silently treating every file as one timepoint.
    """
    match = re.search(regex, name)
    if match is None:
        return None
    raw = match.groupdict().get("T")
    if not raw or not raw.isdigit():
        return None
    return int(raw)


def discover_timepoint_tiffs(tiff_dir: Path, regex: str) -> list[TimepointTiff]:
    """Return the TIFFs in ``tiff_dir``, sorted by parsed timepoint.

    Raises
    ------
    ValueError
        When the folder holds no TIFFs, when no filename yields a timepoint, or
        when two files claim the same timepoint. Each of those would otherwise
        produce a plausible-looking but wrong time axis.
    """
    if "?P<T>" not in regex:
        raise ValueError(f"Timepoint regex must contain a named group 'T'; got {regex!r}")

    files = sorted(p for p in tiff_dir.iterdir() if p.is_file() and p.suffix.lower() in (".tif", ".tiff"))
    if not files:
        raise ValueError(f"No TIFF files in {tiff_dir}")

    found: dict[int, Path] = {}
    unmatched: list[str] = []
    for path in files:
        tp = parse_timepoint(path.name, regex)
        if tp is None:
            unmatched.append(path.name)
            continue
        if tp in found:
            raise ValueError(
                f"Two files claim timepoint {tp}: {found[tp].name} and {path.name}. "
                f"Tighten --tiff-timepoint-regex (currently {regex!r})."
            )
        found[tp] = path

    if not found:
        raise ValueError(
            f"None of the {len(files)} TIFF files in {tiff_dir} matched "
            f"--tiff-timepoint-regex {regex!r}. First few names: {', '.join(f.name for f in files[:3])}"
        )
    if unmatched:
        logger.warning(
            "%d of %d files did not match the timepoint regex and will be skipped: %s",
            len(unmatched),
            len(files),
            ", ".join(unmatched[:5]),
        )

    return [TimepointTiff(path=found[tp], timepoint=tp) for tp in sorted(found)]


def resolve_raw_czi(raw_dir: Path, glob_template: str, timepoint: int) -> Path | None:
    """Return the raw CZI holding ``timepoint``'s acquisition clock, or ``None``.

    ``glob_template`` is formatted with ``tp=timepoint`` and matched against
    ``raw_dir``. More than one match is ambiguous — the earliest-sorting file
    wins and the ambiguity is logged, because the tiles of one timepoint share a
    start time closely enough that picking a different one shifts nothing.
    """
    pattern = glob_template.format(tp=timepoint)
    matches = sorted(raw_dir.glob(pattern))
    if not matches:
        return None
    if len(matches) > 1:
        logger.debug("Timepoint %d matched %d raw CZIs; using %s", timepoint, len(matches), matches[0].name)
    return matches[0]


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def read_czi_acquisition_time(path: Path) -> datetime | None:
    """Return a CZI's ``AcquisitionDateAndTime``, reading only its header.

    Goes through :mod:`bfs2.io.czi_timing`, which seeks straight to the
    ``ZISRAWMETADATA`` segment via the file header. The subblock directory is
    never touched, so this costs the same on a 1 GB tile as on a 914 GB
    concatenation.
    """
    try:
        with CZIByteSource(str(path)) as source:
            xml = read_file_metadata_xml(source).decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001 — one unreadable file must not stop the run
        logger.warning("Could not read CZI metadata from %s: %s", path.name, exc)
        return None

    match = re.search(r"<AcquisitionDateAndTime>([^<]+)</AcquisitionDateAndTime>", xml)
    if match is None:
        return None
    return parse_iso_datetime(match.group(1))


def parse_iso_datetime(text: str) -> datetime | None:
    """Parse a ZEN ISO-8601 timestamp, tolerating the trailing ``Z``.

    ``datetime.fromisoformat`` accepts ``Z`` only from Python 3.11, and ZEN also
    emits sub-second precision beyond microseconds on some writers; both are
    normalised here rather than at every call site.
    """
    value = text.strip()
    if not value:
        return None
    if value.endswith(("Z", "z")):
        value = value[:-1] + "+00:00"
    # Trim over-long fractional seconds (ZEN writes 7 digits; Python takes 6).
    value = re.sub(r"\.(\d{6})\d+", r".\1", value)
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        logger.debug("Unparseable acquisition timestamp: %r", text)
        return None


def collect_acquisition_times(
    raw_dir: Path,
    glob_template: str,
    timepoints: list[int],
    workers: int = DEFAULT_READ_WORKERS,
) -> dict[int, datetime]:
    """Read the acquisition clock for each timepoint from its raw CZI."""

    def one(tp: int) -> tuple[int, datetime | None]:
        path = resolve_raw_czi(raw_dir, glob_template, tp)
        if path is None:
            logger.warning("No raw CZI for timepoint %d (pattern %r)", tp, glob_template.format(tp=tp))
            return tp, None
        return tp, read_czi_acquisition_time(path)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(one, timepoints))

    return {tp: when for tp, when in results if when is not None}


def build_timelapse_timing(times: dict[int, datetime]) -> TimelapseTiming:
    """Turn per-timepoint clocks into deltas and interval statistics.

    Intervals are taken between *consecutive present* timepoints and divided by
    their index gap, so a timepoint whose raw CZI is missing does not report a
    double-length interval into ``TimeIncrement``. A series with
    fewer than two clocks has no measurable interval, and every statistic is
    ``None`` rather than a fabricated zero.
    """
    ordered = sorted(times)
    start = times[ordered[0]] if ordered else None
    delta_t_s = {tp: (times[tp] - start).total_seconds() for tp in ordered} if start else {}

    intervals = [(times[b] - times[a]).total_seconds() / (b - a) for a, b in zip(ordered, ordered[1:], strict=False)]
    if not intervals:
        return TimelapseTiming(times, delta_t_s, None, None, None, None, None)

    return TimelapseTiming(
        times=times,
        delta_t_s=delta_t_s,
        mean_interval_s=statistics.fmean(intervals),
        median_interval_s=statistics.median(intervals),
        min_interval_s=min(intervals),
        max_interval_s=max(intervals),
        stdev_interval_s=statistics.pstdev(intervals) if len(intervals) > 1 else 0.0,
    )


# ---------------------------------------------------------------------------
# CZI source metadata
# ---------------------------------------------------------------------------


def parse_channel_extras(xml_str: str) -> dict[int, ChannelExtras]:
    """Read the per-channel OME extras from CZI XML, keyed by channel index."""
    try:
        root = ElementTree.fromstring(xml_str)
    except ElementTree.ParseError as exc:
        logger.debug("Channel-extras parse failed: %s", exc)
        return {}

    def text(node: ElementTree.Element, path: str) -> str | None:
        found = node.find(path)
        value = (found.text or "").strip() if found is not None else ""
        return value or None

    extras: dict[int, ChannelExtras] = {}
    for idx, node in enumerate(root.iterfind(".//Information/Image/Dimensions/Channels/Channel")):
        detector = node.find("DetectorSettings/Detector")
        laser = node.find("LightSourcesSettings/LightSourceSettings")
        extras[idx] = ChannelExtras(
            color=text(node, "Color"),
            acquisition_mode=text(node, "AcquisitionMode"),
            contrast_method=text(node, "ContrastMethod"),
            illumination_type=text(node, "IlluminationType"),
            detector_id=detector.get("Id") if detector is not None else None,
            laser_wavelength_nm=_as_float(text(laser, "Wavelength") if laser is not None else None),
            laser_attenuation=_as_float(text(laser, "Transmission") if laser is not None else None),
            na_light_sheet=_as_float(text(node, "SPIMIlluminationSettings/NALightSheet")),
            beam_type=text(node, "SPIMIlluminationSettings/BeamType"),
            detection_ranges=text(node, "DetectionWavelength/Ranges"),
        )
    return extras


def _as_float(text: str | None) -> float | None:
    """Return ``text`` as a float, or ``None`` when absent or unparseable."""
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def read_czi_source(czi_path: Path) -> CziSource:
    """Read every file-level field this script embeds, from one CZI header."""
    with CZIByteSource(str(czi_path)) as source:
        xml = read_file_metadata_xml(source).decode("utf-8", "replace")

    voxel_x, voxel_y, voxel_z = _parse_czi_pixel_sizes(xml)
    acquisition = parse_czi_xml_metadata(xml)

    root = ElementTree.fromstring(xml)
    objective = select_detection_objective(root)
    microscope_node = root.find(".//Instrument/Microscopes/Microscope")
    microscope = microscope_node.get("Name") if microscope_node is not None else None

    return CziSource(
        path=czi_path,
        voxel_x_um=voxel_x,
        voxel_y_um=voxel_y,
        voxel_z_um=voxel_z,
        acquisition=acquisition,
        channel_extras=parse_channel_extras(xml),
        objective=objective,
        microscope=microscope or acquisition.instrument,
    )


# ---------------------------------------------------------------------------
# OME-XML construction
# ---------------------------------------------------------------------------


def _ome_color(czi_color: str | None) -> Any:
    """Convert a ZEN ``#AARRGGBB`` colour to an OME ``Color``.

    ZEN leads with alpha; OME's Color is RGBA. Alpha is dropped rather than
    carried through — every ZEN channel writes ``FF`` and OME's parser wants
    alpha as a 0-1 float, so round-tripping it buys nothing.
    """
    if not czi_color:
        return None
    from ome_types.model import Color

    value = czi_color.lstrip("#")
    if len(value) == 8:  # AARRGGBB
        value = value[2:]
    if len(value) != 6:
        return None
    try:
        return Color(f"#{value}")
    except ValueError:
        logger.debug("Unparseable channel colour %r", czi_color)
        return None


def build_provenance_map(
    source: CziSource,
    timing: TimelapseTiming,
    timepoint: int,
    raw_czi: Path | None,
) -> dict[str, str]:
    """Return the key/value pairs recorded in the provenance annotation.

    Everything here answers "where did this number come from" — the two CZIs, the
    timepoint index the filename encoded, the anchor ``DeltaT`` is measured from,
    and how steady the measured cadence was.

    It is also where ZEN vocabulary that OME 2016-06 cannot express is kept:
    ``AcquisitionMode="LatticeLightsheet"`` is written to the Channel as ``Other``
    (see :func:`_enum_or_other`), and the lightsheet NA, beam shape and detection
    ranges have no OME attribute at all. Recording them here means the OME-XML is
    the whole record, not a lossy summary of one.
    """
    pairs: dict[str, str] = {
        "Writer": f"BFS2 embed_czi_metadata_in_tiffs.py {SCRIPT_VERSION}",
        "SourceCZI": str(source.path),
        "TimepointIndex": str(timepoint),
    }
    if raw_czi is not None:
        pairs["TimingSourceCZI"] = str(raw_czi)
    start = timing.start
    if start is not None:
        pairs["SeriesStartTime"] = start.isoformat()
        pairs["DeltaTReference"] = "seconds since SeriesStartTime"
    for key, value in (
        ("MeasuredIntervalMeanSeconds", timing.mean_interval_s),
        ("MeasuredIntervalMedianSeconds", timing.median_interval_s),
        ("MeasuredIntervalMinSeconds", timing.min_interval_s),
        ("MeasuredIntervalMaxSeconds", timing.max_interval_s),
        ("MeasuredIntervalStdevSeconds", timing.stdev_interval_s),
    ):
        if value is not None:
            pairs[key] = f"{value:.4f}"
    if timing.times:
        pairs["MeasuredIntervalCount"] = str(max(0, len(timing.times) - 1))

    for idx in sorted(source.channel_extras):
        extras = source.channel_extras[idx]
        for suffix, value in (
            ("ZenAcquisitionMode", extras.acquisition_mode),
            ("NALightSheet", extras.na_light_sheet),
            ("BeamType", extras.beam_type),
            ("DetectionWavelengthRanges", extras.detection_ranges),
            ("LaserTransmission", extras.laser_attenuation),
        ):
            if value is not None:
                pairs[f"Channel{idx}.{suffix}"] = str(value)
    return pairs


def build_ome_xml(
    existing_xml: str,
    source: CziSource,
    timing: TimelapseTiming,
    timepoint: int,
    raw_czi: Path | None = None,
) -> str:
    """Return the OME-XML to write into one stitched TIFF.

    The file's own geometry is authoritative and is never recomputed: sizes,
    pixel type, dimension order and the ``TiffData`` block are read from
    ``existing_xml`` and left alone. Only calibration, timing, channel identity,
    instrument and provenance are added.

    The result is pure ASCII — non-ASCII characters (the micron sign in
    ``PhysicalSizeXUnit``) become XML numeric references, so the value can be
    stored in a 7-bit TIFF ASCII tag and still parse back to ``µm``.
    """
    from ome_types import from_xml, to_xml
    from ome_types.model import (
        AnnotationRef,
        Channel,
        Detector,
        DetectorSettings,
        Instrument,
        InstrumentRef,
        Laser,
        LightSourceSettings,
        Map,
        MapAnnotation,
        Microscope,
        ObjectiveSettings,
        Plane,
        StructuredAnnotations,
        UnitsLength,
        UnitsTime,
    )

    ome = from_xml(existing_xml)
    if not ome.images:
        raise ValueError("Existing OME-XML declares no Image element")
    image = ome.images[0]
    pixels = image.pixels

    ome.creator = f"BFS2 embed_czi_metadata_in_tiffs.py {SCRIPT_VERSION}"

    # -- Calibration -------------------------------------------------------
    for axis, value in (("x", source.voxel_x_um), ("y", source.voxel_y_um), ("z", source.voxel_z_um)):
        if value is None:
            continue
        setattr(pixels, f"physical_size_{axis}", value)
        setattr(pixels, f"physical_size_{axis}_unit", UnitsLength.MICROMETER)

    # -- Timing ------------------------------------------------------------
    if timing.mean_interval_s is not None:
        pixels.time_increment = timing.mean_interval_s
        pixels.time_increment_unit = UnitsTime.SECOND
    acquired_at = timing.times.get(timepoint)
    if acquired_at is not None:
        image.acquisition_date = acquired_at

    # -- Channels ----------------------------------------------------------
    channels: list[Channel] = []
    for idx in range(pixels.size_c):
        czi_channel = source.acquisition.channels[idx] if idx < len(source.acquisition.channels) else None
        extras = source.channel_extras.get(idx, ChannelExtras())
        channel = Channel(id=f"Channel:0:{idx}", samples_per_pixel=1)
        if czi_channel is not None:
            channel.name = czi_channel.label
            if czi_channel.fluor:
                channel.fluor = czi_channel.fluor
            if czi_channel.excitation_wavelength is not None:
                channel.excitation_wavelength = czi_channel.excitation_wavelength
                channel.excitation_wavelength_unit = UnitsLength.NANOMETER
            if czi_channel.emission_wavelength is not None:
                channel.emission_wavelength = czi_channel.emission_wavelength
                channel.emission_wavelength_unit = UnitsLength.NANOMETER
        colour = _ome_color(extras.color)
        if colour is not None:
            channel.color = colour
        if extras.acquisition_mode:
            channel.acquisition_mode = _enum_or_other(Channel, "acquisition_mode", extras.acquisition_mode)
        if extras.contrast_method:
            channel.contrast_method = _enum_or_other(Channel, "contrast_method", extras.contrast_method)
        if extras.illumination_type:
            channel.illumination_type = _enum_or_other(Channel, "illumination_type", extras.illumination_type)
        if extras.detector_id:
            channel.detector_settings = DetectorSettings(id=_detector_id(idx))
        if extras.laser_wavelength_nm is not None:
            channel.light_source_settings = LightSourceSettings(
                id=_laser_id(idx),
                wavelength=extras.laser_wavelength_nm,
                wavelength_unit=UnitsLength.NANOMETER,
                attenuation=extras.laser_attenuation,
            )
        channels.append(channel)
    pixels.channels = channels

    # -- Planes ------------------------------------------------------------
    # One Plane per channel at TheZ=0. Plane is optional and sparse in the OME
    # schema; one per (Z, C) would be 1902 elements per file saying the same
    # thing about the same timepoint.
    delta_t = timing.delta_t_s.get(timepoint)
    planes: list[Plane] = []
    for idx in range(pixels.size_c):
        plane = Plane(the_z=0, the_c=idx, the_t=0)
        if delta_t is not None:
            plane.delta_t = delta_t
            plane.delta_t_unit = UnitsTime.SECOND
        czi_channel = source.acquisition.channels[idx] if idx < len(source.acquisition.channels) else None
        if czi_channel is not None and czi_channel.exposure_time_ms is not None:
            plane.exposure_time = czi_channel.exposure_time_ms
            plane.exposure_time_unit = UnitsTime.MILLISECOND
        planes.append(plane)
    pixels.planes = planes

    # -- Instrument --------------------------------------------------------
    instrument = Instrument(id="Instrument:0")
    if source.microscope:
        instrument.microscope = Microscope(model=source.microscope)
    objective = _build_objective(source.objective)
    if objective is not None and source.objective is not None:
        instrument.objectives = [objective]
        image.objective_settings = ObjectiveSettings(
            id=objective.id,
            refractive_index=source.objective.refractive_index,
            medium=_enum_or_other(ObjectiveSettings, "medium", source.objective.immersion)
            if source.objective.immersion
            else None,
        )
    detectors: list[Detector] = []
    lasers: list[Laser] = []
    for idx in range(pixels.size_c):
        extras = source.channel_extras.get(idx, ChannelExtras())
        if extras.detector_id:
            detectors.append(Detector(id=_detector_id(idx), model=extras.detector_id))
        if extras.laser_wavelength_nm is not None:
            lasers.append(
                Laser(
                    id=_laser_id(idx),
                    wavelength=extras.laser_wavelength_nm,
                    wavelength_unit=UnitsLength.NANOMETER,
                )
            )
    instrument.detectors = detectors
    instrument.lasers = lasers
    ome.instruments = [instrument]
    image.instrument_ref = InstrumentRef(id=instrument.id)

    # -- Provenance --------------------------------------------------------
    pairs = build_provenance_map(source, timing, timepoint, raw_czi)
    annotation = MapAnnotation(
        id="Annotation:0",
        namespace=PROVENANCE_NAMESPACE,
        value=Map(ms=[Map.M(k=key, value=value) for key, value in pairs.items()]),
    )
    ome.structured_annotations = StructuredAnnotations(map_annotations=[annotation])
    image.annotation_refs = [AnnotationRef(id=annotation.id)]

    xml = to_xml(ome)
    return xml.encode("ascii", "xmlcharrefreplace").decode("ascii")


def _detector_id(index: int) -> str:
    """Stable OME id for the detector serving channel ``index``."""
    return f"Detector:{index}"


def _laser_id(index: int) -> str:
    """Stable OME id for the light source serving channel ``index``."""
    return f"LightSource:{index}"


def _enum_or_other(model: type, field_name: str, value: str) -> Any:
    """Coerce a ZEN string into the OME enum ``model.field_name`` expects.

    OME's vocabularies are closed and ZEN emits values outside them —
    ``LatticeLightsheet`` is not an OME ``AcquisitionMode``. Dropping the whole
    channel over one unmapped word would lose its name too, so an unmapped value
    degrades to ``Other``, the schema's own escape hatch, and the original string
    survives in the provenance annotation.

    Returns ``None`` when the field is not an enum or has no ``Other`` member, so
    the caller writes nothing rather than an invalid value.
    """
    enum_type = _unwrap_enum(model.model_fields[field_name].annotation)
    if enum_type is None:
        return None
    try:
        return enum_type(value)
    except ValueError:
        pass
    normalized = value.lower().replace(" ", "")
    for member in enum_type:
        if str(member.value).lower().replace(" ", "") == normalized:
            return member
    logger.debug("No OME %s for %r; recording as Other", field_name, value)
    return getattr(enum_type, "OTHER", None)


def _unwrap_enum(annotation: Any) -> Any:
    """Return the Enum class inside an ``Optional[SomeEnum]`` annotation."""
    import enum
    import typing

    for candidate in (annotation, *typing.get_args(annotation)):
        if isinstance(candidate, type) and issubclass(candidate, enum.Enum):
            return candidate
    return None


def _build_objective(objective: CZIObjectiveMetadata | None) -> Any:
    """Build an OME ``Objective`` from the CZI's detection objective."""
    from ome_types.model import Objective, UnitsLength

    if objective is None:
        return None
    node = Objective(id="Objective:0")
    node.model = objective.model or objective.name
    node.nominal_magnification = objective.nominal_magnification
    node.lens_na = objective.lens_na
    if objective.immersion:
        node.immersion = _enum_or_other(Objective, "immersion", objective.immersion)
    if objective.working_distance_um is not None:
        node.working_distance = objective.working_distance_um
        node.working_distance_unit = UnitsLength.MICROMETER
    return node


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _first_page(tif: Any) -> Any:
    """Return a TIFF's first page as a ``TiffPage``.

    ``TiffFile.pages[0]`` is typed ``TiffPage | TiffFrame`` and only a
    ``TiffPage`` carries ``tags`` — a frame raises ``AttributeError`` on it. The
    first page of a well-formed file is always a page; this makes that explicit
    rather than letting it fail deep inside a write.
    """
    import tifffile

    page = tif.pages[0]
    if not isinstance(page, tifffile.TiffPage):
        raise ValueError("First TIFF page carries no tags (unexpected TiffFrame)")
    return page


def read_existing_ome_xml(tiff_path: Path) -> str:
    """Return the ``ImageDescription`` of a TIFF's first page."""
    import tifffile

    with tifffile.TiffFile(str(tiff_path)) as tif:
        tag = _first_page(tif).tags.get("ImageDescription")
        if tag is None or not isinstance(tag.value, str):
            raise ValueError(f"{tiff_path.name} has no ImageDescription tag to replace")
        return tag.value


def patch_ome_xml(tiff_path: Path, xml: str, backup_path: Path | None = None) -> None:
    """Replace a TIFF's OME-XML in place, appending if the new value is longer.

    ``TiffTag.overwrite`` writes the packed value at the end of the file and
    repoints the tag when it no longer fits, so no pixel data moves. The file is
    opened ``r+``; the previous value is written to ``backup_path`` *before* the
    tag is touched, so a failed write never leaves the old XML unrecoverable.
    """
    import tifffile

    with tifffile.TiffFile(str(tiff_path), mode="r+") as tif:
        tag = _first_page(tif).tags.get("ImageDescription")
        if tag is None:
            raise ValueError(f"{tiff_path.name} has no ImageDescription tag to replace")
        # Never overwrite an existing backup: a second --apply run would replace
        # the original stitcher XML with the one this script already wrote, and
        # the only copy of what the file started with would be gone.
        if backup_path is not None and not backup_path.exists():
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            backup_path.write_text(str(tag.value), encoding="utf-8")
        tag.overwrite(xml)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--tiff-dir", required=True, type=Path, help="Folder of stitched OME-TIFFs, one per timepoint")
    parser.add_argument("--czi", required=True, type=Path, help="Parent CZI: scaling, channels, objective, instrument")
    parser.add_argument(
        "--raw-czi-dir", type=Path, help="Folder of raw per-timepoint CZIs carrying the acquisition clock"
    )
    parser.add_argument("--raw-czi-glob", default=DEFAULT_RAW_CZI_GLOB, help=f"default: {DEFAULT_RAW_CZI_GLOB}")
    parser.add_argument(
        "--tiff-timepoint-regex", default=DEFAULT_TIMEPOINT_REGEX, help=f"default: {DEFAULT_TIMEPOINT_REGEX}"
    )
    parser.add_argument("--apply", action="store_true", help="Actually write. Without it the run is a dry run.")
    parser.add_argument(
        "--backup-dir",
        type=Path,
        help=(
            "Where to save each file's previous OME-XML "
            "(default: <out-dir>/.ome_xml_backup with --out-dir, else <tiff-dir>/.ome_xml_backup)"
        ),
    )
    parser.add_argument(
        "--out-dir", type=Path, help="Copy each TIFF here and patch the copy, leaving the source untouched"
    )
    parser.add_argument("--limit", type=int, help="Only process the first N timepoints (rehearsal)")
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_READ_WORKERS,
        help=f"Concurrent CZI header reads (default: {DEFAULT_READ_WORKERS})",
    )
    parser.add_argument("--verbose", action="store_true", help="Log at DEBUG")
    return parser


def resolve_backup_dir(backup_dir: Path | None, out_dir: Path | None, tiff_dir: Path) -> Path:
    """Where the pre-patch OME-XML is saved.

    The backup belongs next to the files actually being PATCHED. Defaulting it
    into ``--tiff-dir`` contradicts ``--out-dir``'s promise to leave the source
    untouched, and fails outright with ``PermissionError`` when the stitched
    folder is a read-only network share -- which is the normal case for an
    externally stitched lattice export.
    """
    if backup_dir is not None:
        return backup_dir
    return (out_dir or tiff_dir) / ".ome_xml_backup"


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    targets = discover_timepoint_tiffs(args.tiff_dir, args.tiff_timepoint_regex)
    if args.limit:
        targets = targets[: args.limit]
    logger.info("%d timepoint(s) in %s", len(targets), args.tiff_dir)

    source = read_czi_source(args.czi)
    logger.info(
        "CZI voxel: %s x %s x %s um; channels: %s; objective: %s",
        source.voxel_x_um,
        source.voxel_y_um,
        source.voxel_z_um,
        [c.label for c in source.acquisition.channels],
        source.objective.describe() if source.objective else None,
    )

    timing = TimelapseTiming({}, {}, None, None, None, None, None)
    raw_for: dict[int, Path | None] = {t.timepoint: None for t in targets}
    if args.raw_czi_dir:
        # Timing is measured across the WHOLE series, not just --limit, so a
        # rehearsal on one file still writes the cadence the run really had.
        all_timepoints = [t.timepoint for t in discover_timepoint_tiffs(args.tiff_dir, args.tiff_timepoint_regex)]
        times = collect_acquisition_times(args.raw_czi_dir, args.raw_czi_glob, all_timepoints, args.workers)
        timing = build_timelapse_timing(times)
        raw_for = {t.timepoint: resolve_raw_czi(args.raw_czi_dir, args.raw_czi_glob, t.timepoint) for t in targets}
        logger.info(
            "Measured cadence from %d/%d raw CZIs: mean %.3f s, median %.3f s, min %.3f s, max %.3f s, sd %.3f s",
            len(times),
            len(all_timepoints),
            timing.mean_interval_s or 0.0,
            timing.median_interval_s or 0.0,
            timing.min_interval_s or 0.0,
            timing.max_interval_s or 0.0,
            timing.stdev_interval_s or 0.0,
        )
    else:
        logger.warning("--raw-czi-dir not given: no TimeIncrement or DeltaT will be written")

    backup_dir = resolve_backup_dir(args.backup_dir, args.out_dir, args.tiff_dir)
    written = 0
    for target in targets:
        destination = target.path
        if args.out_dir:
            destination = args.out_dir / target.path.name

        existing = read_existing_ome_xml(target.path)
        xml = build_ome_xml(existing, source, timing, target.timepoint, raw_for.get(target.timepoint))

        if not args.apply:
            logger.info("[dry run] %s: %d -> %d bytes of OME-XML", target.path.name, len(existing), len(xml))
            if target is targets[0]:
                logger.info("[dry run] first file would receive:\n%s", xml)
            continue

        if args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                logger.info("Copying %s -> %s", target.path.name, args.out_dir)
                shutil.copy2(target.path, destination)

        patch_ome_xml(destination, xml, backup_dir / f"{target.path.stem}.ome.xml")
        written += 1
        logger.info("Patched %s (%d bytes of OME-XML)", destination.name, len(xml))

    if args.apply:
        logger.info("Patched %d file(s); previous XML saved under %s", written, backup_dir)
    else:
        logger.info("Dry run — nothing written. Re-run with --apply.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
