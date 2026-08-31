"""
ND2 channel metadata extraction for OME-Zarr provenance.

Parses Nikon ND2 files using the ``nd2`` library to pull per-channel
acquisition settings that populate rich ``omero.channels[]`` entries in
OME-Zarr v0.5: excitation/emission wavelengths, fluorophore names, exposure
time, detector gain, laser power, objective description, and confocal pinhole
size.

These fields are not part of the OME-Zarr spec proper, but additional keys
inside ``omero.channels[]`` are permitted by the spec and provide critical
provenance for reproducibility and publication.

The parser is tolerant: missing fields return ``None`` and a channel dict
with just a ``label`` is always returned so callers can fall back to
index-based defaults.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ND2ChannelMetadata:
    """Per-channel acquisition metadata extracted from an ND2 file.

    All numeric fields are ``None`` when the corresponding attribute is absent,
    letting the OME-Zarr writer omit the key instead of writing a bogus zero.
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

    def to_dict(self) -> dict[str, str | float]:
        """Return a JSON-serializable dict with ``None`` values stripped."""
        out: dict[str, str | float] = {"label": self.label}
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
class ND2AcquisitionMetadata:
    """File-level acquisition metadata (objective, instrument, date)."""

    objective: str | None = None
    instrument: str | None = None
    acquisition_date: str | None = None
    channels: list[ND2ChannelMetadata] = field(default_factory=list)

    def to_dict(self) -> dict[str, str | list[dict[str, str | float]]]:
        out: dict[str, str | list[dict[str, str | float]]] = {}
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
# Public API
# ---------------------------------------------------------------------------


def extract_nd2_metadata(nd2_path: str) -> ND2AcquisitionMetadata:
    """Open an ND2 file and extract acquisition metadata.

    Uses the ``nd2`` library (already a BFS dependency via
    :mod:`bfs2.io.remote_file_utils`) to access structured channel and
    microscope metadata.

    Parameters
    ----------
    nd2_path : str
        Local path to a ``.nd2`` file.

    Returns
    -------
    ND2AcquisitionMetadata
        Parsed metadata. Returns an empty instance on any failure so callers
        can degrade gracefully.
    """
    try:
        import nd2  # noqa: PLC0415  — optional dependency, lazy import
    except ImportError:
        logger.debug("nd2 library not available; skipping rich ND2 metadata")
        return ND2AcquisitionMetadata()

    try:
        with nd2.open(nd2_path) as f:
            return _parse_nd2_file(f)
    except Exception as exc:
        logger.warning("Could not open ND2 %s for metadata extraction: %s", nd2_path, exc)
        return _channel_labels_only(nd2_path)


def _channel_labels_only(nd2_path: str) -> ND2AcquisitionMetadata:
    """Recover just the channel labels when ``nd2`` cannot open the file.

    ``nd2`` refuses a file whose experiment record never finalized (every loop
    typeless, ``LoopType.Unknown``), and the objective, instrument and date it
    would have supplied are genuinely unrecoverable -- an unfinalized
    acquisition is missing ``ImageTextInfoLV!`` entirely, which is where they
    live. The channel names are not: RemoteND2Reader parses them from chunks
    that are present. Returning them keeps an OME-Zarr's channels labelled
    instead of anonymous, which is what an empty result produced.
    """
    try:
        from bfs2.io.remote_file_utils import RemoteND2Reader

        with RemoteND2Reader(nd2_path) as reader:
            names = list(reader.channels)
    except Exception as exc:
        logger.debug("RemoteND2Reader could not supply channel labels for %s: %s", nd2_path, exc)
        return ND2AcquisitionMetadata()

    if not names:
        return ND2AcquisitionMetadata()
    logger.info(
        "Recovered %d channel label(s) for %s from RemoteND2Reader; objective, instrument "
        "and acquisition date are not present in this file.",
        len(names),
        nd2_path,
    )
    return ND2AcquisitionMetadata(
        channels=[ND2ChannelMetadata(index=i, label=name) for i, name in enumerate(names)]
    )


def merge_nd2_channel_metadata(
    base_labels: list[str | int],
    nd2_channels: list[ND2ChannelMetadata],
) -> list[dict[str, str | float]]:
    """Merge user-supplied labels with parsed ND2 metadata.

    Matches ND2 channels to ``base_labels`` by index. If the ND2 file has
    fewer channels than ``base_labels``, the extras get a minimal dict with
    just ``label``. If the ND2 has more, they are dropped.

    Parameters
    ----------
    base_labels : list
        Labels the converter already has (channel name map or file naming
        regex).
    nd2_channels : list of ND2ChannelMetadata
        Per-channel metadata parsed from the source ND2 file.

    Returns
    -------
    list of dict
        One dict per entry in ``base_labels``, suitable for merging into an
        ``omero.channels[]`` entry.
    """
    merged: list[dict[str, str | float]] = []
    nd2_by_index = {c.index: c for c in nd2_channels}

    for idx, label in enumerate(base_labels):
        label_text = str(label) if label is not None else f"C{idx}"
        entry: dict[str, str | float] = {"label": label_text}
        nd2_meta = nd2_by_index.get(idx)
        if nd2_meta is not None:
            # Overlay the rich fields but keep the base label — the converter
            # has already built a layer-friendly prefix into it.
            nd2_dict = nd2_meta.to_dict()
            nd2_dict.pop("label", None)
            entry.update(nd2_dict)
        merged.append(entry)

    return merged


# ---------------------------------------------------------------------------
# Internal parsing helpers
# ---------------------------------------------------------------------------


def _parse_nd2_file(f: Any) -> ND2AcquisitionMetadata:
    """Parse an open ``nd2.ND2File`` for acquisition metadata."""
    camera_data = _get_per_channel_camera_data(f)

    meta = ND2AcquisitionMetadata()
    meta.objective = _parse_objective(f)
    meta.instrument = _parse_instrument(f)
    meta.acquisition_date = _parse_acquisition_date(f)
    meta.channels = _parse_channels(f, camera_data)
    return meta


def _safe_float(val: Any) -> float | None:
    """Convert to float, returning ``None`` on failure."""
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _safe_attr(obj: Any, attr_path: str) -> Any:
    """Safely access a dotted attribute path, returning ``None`` on any error."""
    try:
        for part in attr_path.split("."):
            if obj is None:
                return None
            obj = getattr(obj, part, None)
        return obj
    except Exception:
        return None


def _parse_objective(f: Any) -> str | None:
    """Extract objective description from the first channel's microscope block.

    NIS-Elements writes the objective name to the microscope block shared by
    all channels; reading from ``channels[0]`` is sufficient.
    """
    try:
        channels = f.metadata.channels
        if not channels:
            return None
        mic = _safe_attr(channels[0], "microscope")
        if mic is None:
            return None

        name = getattr(mic, "objectiveName", None)
        mag = _safe_float(getattr(mic, "objectiveMagnification", None))
        na = _safe_float(getattr(mic, "objectiveNumericalAperture", None))

        # Prefer a descriptive name written by NIS-Elements (e.g.
        # "Plan Apo Lambda 40x Oil DIC N2").
        if name and name.strip():
            return name.strip()

        # Fall back to building a compact string from numeric components.
        parts: list[str] = []
        if mag is not None:
            parts.append(f"{int(mag)}x" if mag.is_integer() else f"{mag:g}x")
        if na is not None:
            parts.append(f"NA {na:g}")
        return " ".join(parts) if parts else None
    except Exception:
        return None


def _parse_instrument(f: Any) -> str | None:
    """Extract microscope/system name from the ND2 text info block.

    NIS-Elements embeds the system name in the ``capturing`` or
    ``description`` text fields, typically as ``Microscope: <name>`` or
    ``System: <name>``.
    """
    try:
        text = f.text_info
        if not isinstance(text, dict):
            return None
        for key in ("capturing", "description", "Capturing", "Description"):
            val = text.get(key, "")
            if not isinstance(val, str):
                continue
            for line in val.splitlines():
                line = line.strip()
                lower = line.lower()
                if lower.startswith("microscope:"):
                    name = line.split(":", 1)[1].strip()
                    if name:
                        return name
                elif lower.startswith("system:"):
                    name = line.split(":", 1)[1].strip()
                    if name:
                        return name
    except Exception:
        pass
    return None


def _parse_acquisition_date(f: Any) -> str | None:
    """Extract acquisition timestamp from the ND2 text info block."""
    try:
        text = f.text_info
        if not isinstance(text, dict):
            return None
        for key in ("date", "Date", "DateTime", "datetime"):
            val = text.get(key)
            if val and isinstance(val, str):
                return val.strip()
    except Exception:
        pass
    return None


def _get_per_channel_camera_data(f: Any) -> dict[int, dict[str, float]]:
    """Extract per-channel camera settings (exposure, gain, laser power).

    Returns a dict mapping channel index to a partial dict with any of:
    ``exposure_time_ms``, ``detector_gain``, ``laser_power``.
    Silently returns an empty dict if extraction fails or is unsupported.

    Two strategies are tried in order:

    1. Structured experiment loops via ``f.experiment`` (CAM loop objects).
    2. Unstructured raw metadata via ``f.unstructured_metadata()``
       (nd2 library >= 0.10).
    """
    result: dict[int, dict[str, float]] = {}

    # Strategy 1: structured experiment (nd2 library exposes typed loop objects)
    try:
        exp = f.experiment
        if exp:
            _extract_camera_from_experiment_loops(exp, result)
    except Exception:
        pass

    # Strategy 2: raw metadata dict (available in nd2 >= 0.10)
    if not result:
        try:
            raw = f.unstructured_metadata()
            if isinstance(raw, dict):
                _extract_camera_from_raw_metadata(raw, result)
        except Exception:
            pass

    return result


def _extract_camera_from_experiment_loops(
    exp: Any,
    result: dict[int, dict[str, float]],
) -> None:
    """Walk experiment loop objects looking for camera channel data.

    The nd2 library represents the acquisition experiment as a list of loop
    objects (``ZStackLoop``, ``TimeLoop``, ``NETimeLoop``, ``SpectLoop``). A
    camera loop (``CAMLoop``) — if present — carries per-channel
    ``exposureMs`` and ``gain`` under ``parameters.channels[i]``.
    """
    loops = exp if isinstance(exp, (list, tuple)) else [exp]
    for loop in loops:
        type_name = type(loop).__name__
        if "CAM" in type_name or "Camera" in type_name:
            params = getattr(loop, "parameters", None)
            if params is None:
                continue
            ch_list = getattr(params, "channels", None)
            if not ch_list:
                continue
            for idx, cam_ch in enumerate(ch_list):
                entry: dict[str, float] = {}
                exp_ms = _safe_float(getattr(cam_ch, "exposureMs", None))
                if exp_ms is not None:
                    entry["exposure_time_ms"] = exp_ms
                gain = _safe_float(getattr(cam_ch, "gain", None))
                if gain is not None:
                    entry["detector_gain"] = gain
                if entry:
                    result[idx] = entry


def _extract_camera_from_raw_metadata(
    raw: dict[str, Any],
    result: dict[int, dict[str, float]],
) -> None:
    """Parse exposure/gain from the unstructured ``SLxExperiment`` metadata.

    In the raw ND2 binary format, camera loop entries (``eType == 6``) store
    per-channel exposure in ``uiExposureTime`` (microseconds).
    """
    exp_block = raw.get("SLxExperiment", {})
    if not isinstance(exp_block, dict):
        return

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if str(node.get("eType", "")) == "6":  # CAM loop
            pars = node.get("uLoopPars", {})
            planes = pars.get("pPlanes", pars.get("channels", {})) if isinstance(pars, dict) else {}
            if isinstance(planes, dict):
                for key in sorted(planes.keys()):
                    try:
                        idx = int(key)
                    except (TypeError, ValueError):
                        continue
                    ch_pars = planes[key]
                    if not isinstance(ch_pars, dict):
                        continue
                    entry: dict[str, float] = {}
                    exp_us = ch_pars.get("uiExposureTime")
                    if exp_us is not None:
                        entry["exposure_time_ms"] = float(exp_us) / 1000.0
                    if entry:
                        result[idx] = entry
        for next_key in ("ppNextLevelEx", "pNextLevel"):
            next_level = node.get(next_key, {})
            if isinstance(next_level, dict):
                for sub in next_level.values():
                    _walk(sub)

    _walk(exp_block)


def _parse_channels(
    f: Any,
    camera_data: dict[int, dict[str, float]],
) -> list[ND2ChannelMetadata]:
    """Extract per-channel metadata from an open ND2 file.

    In NIS-Elements, channel names are the fluorophore names (e.g. ``EGFP``,
    ``mScarlet3``, ``DAPI``), so ``label == fluor`` for user-named channels.
    Auto-generated fallback names (``C0``, ``C1``, …) do not set ``fluor``.
    """
    channels: list[ND2ChannelMetadata] = []
    try:
        ch_metas = f.metadata.channels
    except Exception:
        return channels

    if not ch_metas:
        return channels

    for idx, ch_meta in enumerate(ch_metas):
        # `_safe_attr` returns Any; nd2 occasionally exposes non-string channel
        # names (numpy scalars, None) so coerce to a clean str before any
        # string-only operations to keep extraction resilient per file.
        raw_label = _safe_attr(ch_meta, "channel.name")
        label = raw_label.strip() if isinstance(raw_label, str) and raw_label.strip() else f"C{idx}"
        # NIS-Elements channel names double as fluorophore names.
        fluor: str | None = label if not (label.startswith("C") and label[1:].isdigit()) else None

        excitation = _safe_float(_safe_attr(ch_meta, "channel.excitationLambdaNm"))
        emission = _safe_float(_safe_attr(ch_meta, "channel.emissionLambdaNm"))
        pinhole = _safe_float(_safe_attr(ch_meta, "microscope.pinholeDiameterUm"))

        cam = camera_data.get(idx, {})
        channels.append(
            ND2ChannelMetadata(
                index=idx,
                label=label,
                fluor=fluor,
                excitation_wavelength=excitation,
                emission_wavelength=emission,
                exposure_time_ms=cam.get("exposure_time_ms"),
                detector_gain=cam.get("detector_gain"),
                laser_power=cam.get("laser_power"),
                pinhole_size_um=pinhole,
            )
        )

    return channels
