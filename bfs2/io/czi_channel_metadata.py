"""
CZI channel metadata extraction for OME-Zarr provenance.

Parses the Zeiss CZI XML metadata block to pull per-channel acquisition
settings that are required by the OME-Zarr v0.5 writer to populate rich
``omero.channels[]`` entries: excitation/emission wavelengths, fluorophore
names, exposure time, detector gain, laser power, objective description,
and confocal pinhole size.

These fields are not part of the OME-Zarr spec proper, but additional keys
inside ``omero.channels[]`` are permitted by the spec and provide critical
provenance for reproducibility and publication.

The parser is tolerant: missing fields return ``None`` and a channel dict
with just a ``label`` is always returned so callers can fall back to
index-based defaults.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from xml.etree import ElementTree

logger = logging.getLogger(__name__)


# Zeiss CZI XML namespace used by Zen 3.x+ files. Older files may use
# no namespace, so the parser tries both.
_CZI_NS = {"m": "http://www.zeiss.com/2019/01/01"}


@dataclass
class CZIChannelMetadata:
    """Per-channel acquisition metadata extracted from a CZI file.

    All numeric fields are ``None`` when the corresponding tag is absent,
    letting the OME-Zarr writer omit the key instead of writing a bogus
    zero.
    """

    index: int
    label: str
    fluor: str | None = None
    excitation_wavelength: float | None = None
    emission_wavelength: float | None = None
    exposure_time_ms: float | None = None
    detector_gain: float | None = None
    laser_power: float | None = None
    pinhole_size_um: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict with ``None`` values stripped."""
        out: dict[str, Any] = {"label": self.label}
        for key in (
            "fluor",
            "excitation_wavelength",
            "emission_wavelength",
            "exposure_time_ms",
            "detector_gain",
            "laser_power",
            "pinhole_size_um",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        return out


@dataclass
class CZIAcquisitionMetadata:
    """File-level acquisition metadata (objective, instrument, date)."""

    objective: str | None = None
    instrument: str | None = None
    acquisition_date: str | None = None
    channels: list[CZIChannelMetadata] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.objective is not None:
            out["objective"] = self.objective
        if self.instrument is not None:
            out["instrument"] = self.instrument
        if self.acquisition_date is not None:
            out["acquisition_date"] = self.acquisition_date
        if self.channels:
            out["channels"] = [c.to_dict() for c in self.channels]
        return out


# ---------------------------------------------------------------------------
# XML parsing helpers
# ---------------------------------------------------------------------------


def _namespaced(path: str) -> str:
    """Rewrite an ElementPath expression to prefix element names with ``m:``.

    Only element-name tokens are rewritten; leading dots, ``//`` double
    slashes, attribute filters, and empty segments (from ``//``) are
    passed through untouched.
    """
    parts = path.split("/")
    out: list[str] = []
    for part in parts:
        if not part or part == ".":
            out.append(part)
        elif part.startswith("m:") or part.startswith("@") or part.startswith("["):
            out.append(part)
        else:
            out.append(f"m:{part}")
    return "/".join(out)


def _find(element: ElementTree.Element, path: str) -> ElementTree.Element | None:
    """Find a child element by path, trying namespaced and bare variants."""
    if element is None:
        return None
    # Try namespaced first (Zen 3.x+)
    try:
        found = element.find(_namespaced(path), _CZI_NS)
        if found is not None:
            return found
    except SyntaxError:
        pass
    # Fall back to bare names (older CZI files)
    return element.find(path)


def _findall(element: ElementTree.Element, path: str) -> list[ElementTree.Element]:
    """Find all matching children, trying namespaced and bare variants."""
    if element is None:
        return []
    try:
        found = element.findall(_namespaced(path), _CZI_NS)
        if found:
            return found
    except SyntaxError:
        pass
    return element.findall(path)


def _find_first_by_tag(root: ElementTree.Element, tag: str) -> ElementTree.Element | None:
    """Find the first descendant whose local name matches, ignoring namespace."""
    for element in root.iter():
        if element.tag.rpartition("}")[2] == tag:
            return element
    return None


def _get_text_float(element: ElementTree.Element | None, path: str) -> float | None:
    """Find the first matching child and return its text as a float, or None."""
    if element is None:
        return None
    child = _find(element, path)
    if child is None or child.text is None:
        return None
    try:
        return float(child.text)
    except (TypeError, ValueError):
        return None


def _get_text_str(element: ElementTree.Element | None, path: str) -> str | None:
    """Find the first matching child and return its text as a string, or None."""
    if element is None:
        return None
    child = _find(element, path)
    if child is None or child.text is None:
        return None
    text = child.text.strip()
    return text or None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_czi_xml_metadata(xml_str: str) -> CZIAcquisitionMetadata:
    """Parse a raw CZI XML metadata string.

    This is the core parser — takes an XML string (as returned by
    ``pylibCZIrw.czi_reader.GetXmlMetadata()`` or ``aicspylibczi``) and
    returns a :class:`CZIAcquisitionMetadata` with per-channel details.

    Parameters
    ----------
    xml_str : str
        The XML metadata block from a CZI file.

    Returns
    -------
    CZIAcquisitionMetadata
        File-level acquisition metadata. Returns an empty instance (no
        channels, no objective) if parsing fails so callers can still
        proceed with index-based defaults.
    """
    if not xml_str:
        return CZIAcquisitionMetadata()

    try:
        root = ElementTree.fromstring(xml_str)
    except ElementTree.ParseError as exc:
        logger.debug("CZI XML metadata parse failed: %s", exc)
        return CZIAcquisitionMetadata()

    meta = CZIAcquisitionMetadata()

    # File-level info
    meta.objective = _parse_objective(root)
    meta.instrument = _parse_instrument(root)
    meta.acquisition_date = _parse_acquisition_date(root)

    # Per-channel info
    meta.channels = _parse_channels(root)

    return meta


def parse_czi_scene_names(xml_str: str, scene_indices: Sequence[int]) -> list[str]:
    """Parse per-scene display names from a CZI XML metadata string.

    Zeiss stores scene names under
    ``Metadata/Information/Image/Dimensions/S/Scenes``, keyed by the file's real
    scene ``Index`` — which is not always 0-based, since split acquisitions can
    start at 65. ``scene_indices`` supplies those real indices in logical order
    (:attr:`bfs2.io.czi_reader.CZIReader.scene_indices`), so the returned list
    lines up positionally with the logical scene numbering callers use.

    A well-plate ``Shape`` name is appended when present (e.g. ``"P3-D9"``),
    matching what bioio-czi reports. Scenes with no name in the XML keep a
    ``"Scene {i}"`` placeholder, so the result is always the same length as
    ``scene_indices``.

    Parameters
    ----------
    xml_str : str
        The XML metadata block from a CZI file.
    scene_indices : Sequence[int]
        The file's real CZI scene indices, in logical order.

    Returns
    -------
    list of str
        One name per entry in ``scene_indices``.
    """
    names = [f"Scene {i}" for i in range(len(scene_indices))]
    if not xml_str:
        return names

    try:
        root = ElementTree.fromstring(xml_str)
    except ElementTree.ParseError as exc:
        logger.debug("CZI XML scene-name parse failed: %s", exc)
        return names

    # Use the specific path first so Scene elements belonging to experiment
    # templates or display settings elsewhere in the document aren't matched.
    # _find tries the namespaced form before the bare one — a plain
    # root.find() would never match a Zen 3.x document and would always fall
    # through to the unscoped tag search below.
    # Both root shapes get a scoped path: `ImageDocument` wraps the `Metadata`
    # element, while `get_xml_metadata` can hand back `Metadata` itself. Without
    # the second path a bare root fell straight through to the unscoped search
    # and picked up an experiment-template `Scenes` block appearing earlier in
    # the document, yielding template names instead of image scene names.
    container = _find(root, "./Metadata/Information/Image/Dimensions/S/Scenes")
    if container is None:
        container = _find(root, "./Information/Image/Dimensions/S/Scenes")
    if container is None:
        container = _find_first_by_tag(root, "Scenes")
    if container is None:
        return names

    by_index = {el.get("Index"): el for el in container if el.get("Index") is not None}
    for list_idx, czi_idx in enumerate(scene_indices):
        scene_el = by_index.get(str(czi_idx))
        if scene_el is None:
            continue
        name = scene_el.get("Name")
        if not name:
            continue
        shape_el = _find(scene_el, "Shape")
        if shape_el is not None:
            shape_name = shape_el.get("Name")
            if shape_name:
                name = f"{name}-{shape_name}"
        names[list_idx] = name

    return names


def extract_czi_metadata(czi_path: str) -> CZIAcquisitionMetadata:
    """Open a CZI file and extract acquisition metadata.

    Uses ``pylibCZIrw`` directly (already a BFS dependency via
    :mod:`bfs2.io.czi_reader`) so we avoid the BioImage overhead.

    Parameters
    ----------
    czi_path : str
        Local path to a ``.czi`` file.

    Returns
    -------
    CZIAcquisitionMetadata
        Parsed metadata. Returns an empty instance on any failure so
        callers can degrade gracefully.
    """
    try:
        import _pylibCZIrw  # noqa: PLC0415  — optional dependency, lazy import
    except ImportError:
        logger.debug("_pylibCZIrw not available; skipping rich CZI metadata")
        return CZIAcquisitionMetadata()

    try:
        reader = _pylibCZIrw.czi_reader(czi_path)
    except Exception as exc:
        logger.warning("Could not open CZI %s for metadata extraction: %s", czi_path, exc)
        return CZIAcquisitionMetadata()

    try:
        xml_str = reader.GetXmlMetadata()
    except Exception as exc:
        logger.warning("Could not read CZI XML metadata from %s: %s", czi_path, exc)
        xml_str = ""
    finally:
        try:
            reader.close()
        except Exception:
            pass

    return parse_czi_xml_metadata(xml_str)


# ---------------------------------------------------------------------------
# Section parsers
# ---------------------------------------------------------------------------


def _parse_objective(root: ElementTree.Element) -> str | None:
    """Extract objective description from CZI XML.

    Zeiss stores the objective under
    ``Instrument/Objectives/Objective`` with child elements ``Model``,
    ``ImmersionType``, ``LensNA``, and ``NominalMagnification``. We build
    a human-friendly string like ``"Plan-Apo 40x/1.3 Oil"``.
    """
    obj_node = _find(root, ".//Instrument/Objectives/Objective")
    if obj_node is None:
        return None

    model = _get_text_str(obj_node, "Model") or _get_text_str(obj_node, "Manufacturer/Model")
    mag = _get_text_float(obj_node, "NominalMagnification")
    na = _get_text_float(obj_node, "LensNA")
    immersion = _get_text_str(obj_node, "ImmersionType") or _get_text_str(obj_node, "Immersion")

    parts: list[str] = []
    if model:
        parts.append(model)
    if mag is not None:
        parts.append(f"{int(mag)}x" if mag.is_integer() else f"{mag:g}x")
    if na is not None:
        parts.append(f"NA {na:g}")
    if immersion:
        parts.append(immersion)

    if not parts:
        return None
    return " ".join(parts)


def _parse_instrument(root: ElementTree.Element) -> str | None:
    """Extract instrument/microscope name from CZI XML."""
    node = _find(root, ".//Instrument/Microscopes/Microscope")
    if node is None:
        return None
    # Try attribute first (Zen writes the friendly name here)
    name = node.get("Name")
    if name:
        return name.strip() or None
    return _get_text_str(node, "System") or _get_text_str(node, "UserDefinedName")


def _parse_acquisition_date(root: ElementTree.Element) -> str | None:
    """Extract acquisition timestamp (ISO 8601) from CZI XML."""
    return _get_text_str(root, ".//Information/Document/CreationDate") or _get_text_str(
        root, ".//Information/Image/AcquisitionDateAndTime"
    )


def _parse_channels(root: ElementTree.Element) -> list[CZIChannelMetadata]:
    """Extract per-channel acquisition settings.

    Channel data in CZI lives under
    ``Information/Image/Dimensions/Channels/Channel``. The pinhole,
    exposure time, and detector settings are tucked inside
    ``DetectorSettings`` and ``LightSourcesSettings``.
    """
    channel_nodes = _findall(root, ".//Information/Image/Dimensions/Channels/Channel")
    out: list[CZIChannelMetadata] = []

    for idx, node in enumerate(channel_nodes):
        label = node.get("Name") or node.get("Id") or f"C{idx}"

        fluor = _get_text_str(node, "Fluor") or _get_text_str(node, "Dye") or _get_text_str(node, "DyeName")

        excitation = _get_text_float(node, "ExcitationWavelength")
        emission = _get_text_float(node, "EmissionWavelength")

        exposure_us = _get_text_float(node, "ExposureTime")
        # Zeiss exposure units: microseconds per subblock (divided by 1000 -> ms)
        exposure_ms = exposure_us / 1000.0 if exposure_us is not None else None

        # Pinhole — usually in meters, convert to micrometers
        pinhole_m = _get_text_float(node, "PinholeSize")
        pinhole_um = pinhole_m * 1e6 if pinhole_m is not None else None

        detector_gain = _get_text_float(node, "DetectorSettings/Gain") or _get_text_float(
            node, "DetectorSettings/Voltage"
        )

        # Laser power — Zeiss stores as a fraction (0-1) or a percent;
        # leave raw so the Nature Methods manuscript can interpret it
        # alongside the instrument reference.
        laser_power = _get_text_float(node, "LightSourcesSettings/LightSourceSettings/Intensity")

        out.append(
            CZIChannelMetadata(
                index=idx,
                label=label,
                fluor=fluor,
                excitation_wavelength=excitation,
                emission_wavelength=emission,
                exposure_time_ms=exposure_ms,
                detector_gain=detector_gain,
                laser_power=laser_power,
                pinhole_size_um=pinhole_um,
            )
        )

    return out


def merge_channel_metadata(
    base_labels: list[str | int],
    czi_channels: list[CZIChannelMetadata],
) -> list[dict[str, Any]]:
    """Merge user-supplied labels with parsed CZI metadata.

    Matches CZI channels to ``base_labels`` by index. If the CZI has
    fewer channels than ``base_labels``, the extras get a minimal dict
    with just ``label``. If the CZI has more, they are dropped.

    Parameters
    ----------
    base_labels : list
        The labels the converter already has (usually from the channel
        name map or file naming regex).
    czi_channels : list of CZIChannelMetadata
        Per-channel metadata parsed from the source CZI.

    Returns
    -------
    list of dict
        One dict per entry in ``base_labels``, each suitable for merging
        into an ``omero.channels[]`` entry.
    """
    merged: list[dict[str, Any]] = []
    czi_by_index = {c.index: c for c in czi_channels}

    for idx, label in enumerate(base_labels):
        label_text = str(label) if label is not None else f"C{idx}"
        entry: dict[str, Any] = {"label": label_text}
        czi_meta = czi_by_index.get(idx)
        if czi_meta is not None:
            # Overlay the rich fields but keep the base label — the converter
            # has already built a layer-friendly prefix into it.
            czi_dict = czi_meta.to_dict()
            czi_dict.pop("label", None)
            entry.update(czi_dict)
        merged.append(entry)

    return merged
