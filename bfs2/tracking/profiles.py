"""Choose a tracking profile from what the acquisition says, and apply it to a new run.

The settings themselves live in :data:`bfs2.tracking.auto_tuner.TRACKING_PROFILES`; this
module only decides WHICH profile a dataset gets and which of its values may be written.

Two rules keep it from fighting the user:

- A profile is applied once, when tracking is set up for a run, and ``track_profile``
  then records it (``auto`` -> the profile's name). A project whose ``track_profile`` is
  already a name or ``none`` is never changed again, so a value the user later edits back
  to its default stays where they put it.
- Only settings still at their registry default are written. A value the user changed
  before the profile was applied is kept and reported, never overwritten.

Detection reads the instrument, not the geometry: Zeiss writes ``Lattice Lightsheet`` as
the CZI's ``Instrument/Microscopes/Microscope@Name`` and ``LatticeLightsheet`` as every
channel's ``AcquisitionMode``, and ``scripts/embed_czi_metadata_in_tiffs.py`` carries both
into an externally stitched OME-TIFF (``Microscope@Model`` and the
``ChannelN.ZenAcquisitionMode`` annotation). Isotropic voxels alone are NOT used: any
deskewed or resampled volume is isotropic, and the lattice profile's 9.5 um search radius
and ~5 min cadence assumptions do not follow from voxel shape.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: ``track_profile`` value meaning "not resolved yet: detect at the next run set-up".
AUTO = "auto"
#: ``track_profile`` value meaning "never apply a profile automatically".
NONE = "none"
#: The profile applied to Zeiss Lattice Lightsheet 7 data.
LATTICE = "lattice"

#: Normalised instrument / acquisition-mode text that identifies lattice light-sheet data.
_LATTICE_TOKEN = "latticelightsheet"


@dataclass
class ProfileSetup:
    """What setting up a run's tracking profile decided.

    ``updates`` is every CSV row to write, ``track_profile`` included when a profile was
    applied; ``kept`` maps each profile setting the user had already changed to the value
    that was kept. ``reason`` says why, in words a user can act on.
    """

    profile: str | None
    updates: dict[str, Any] = field(default_factory=dict)
    kept: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


def _normalise(text: Any) -> str:
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


def _metadata_strings(metadata: Any) -> list[tuple[str, str]]:
    """(field, value) pairs that can name the instrument or the acquisition mode."""
    if metadata is None:
        return []
    if isinstance(metadata, Mapping):
        items = list(metadata.items())
        channels = metadata.get("channels")
        if isinstance(channels, list):
            for i, channel in enumerate(channels):
                if isinstance(channel, Mapping):
                    items.extend((f"Channel{i}.{k}", v) for k, v in channel.items())
    else:
        items = [(name, getattr(metadata, name, None)) for name in ("instrument", "microscope")]
    wanted = ("microscope", "instrument", "acquisitionmode")
    return [(str(k), str(v)) for k, v in items if v and any(w in _normalise(k) for w in wanted)]


def detect_tracking_profile(metadata: Any, params: Mapping[str, Any]) -> tuple[str | None, str]:
    """The profile this dataset should track with, and the evidence for it.

    ``metadata`` is whatever BFS read about the acquisition: the dict from
    :func:`read_profile_metadata`, an OME summary (``read_tiff_ome_summary``), a
    ``CZIAcquisitionMetadata`` or its ``to_dict()``, or None. ``params`` adds the user's
    own statement, ``dataset_modality=lattice_lightsheet``. ``epifluorescence`` is NOT
    taken as evidence against: that row picks the z-attenuation correction, and the
    AICS61 lattice recipes set it deliberately on lattice data.
    """
    modality = str(params.get("dataset_modality") or "auto").strip().lower()
    if modality == "lattice_lightsheet":
        return LATTICE, "dataset_modality is lattice_lightsheet"
    for key, value in _metadata_strings(metadata):
        if _LATTICE_TOKEN in _normalise(value):
            return LATTICE, f"the acquisition metadata says {key} = {value!r}"
    return None, "the acquisition metadata names no lattice light-sheet instrument"


def tracking_profile_for(metadata: Any, params: Mapping[str, Any]) -> str | None:
    """Profile name for this dataset (``"lattice"`` for lattice light-sheet data), or None."""
    return detect_tracking_profile(metadata, params)[0]


def _registry_defaults() -> dict[str, str]:
    from bfs2.config._default_params import DEFAULT_PARAMS

    return {row["Parameter"]: str(row["Value"]) for row in DEFAULT_PARAMS}


def same_setting(current: Any, value: Any) -> bool:
    """Whether a CSV cell holds ``value``, compared as ``value``'s type (``"0.50"`` == 0.5)."""
    if current is None:
        return False
    try:
        if isinstance(value, bool):
            return (
                str(current).strip().lower() in ("true", "1", "yes")
                if value
                else str(current).strip().lower() in ("false", "0", "no")
            )
        if isinstance(value, int | float):
            return float(str(current).strip()) == float(value)
    except (TypeError, ValueError):
        return False
    return str(current).strip().lower() == str(value).strip().lower()


def _is_default(params: Mapping[str, Any], key: str, value: Any, defaults: Mapping[str, str]) -> bool:
    current = params.get(key)
    if current is None or (isinstance(current, str) and not current.strip()):
        return True
    default = defaults.get(key)
    return default is not None and same_setting(current, _typed_like(default, value))


def _typed_like(text: str, value: Any) -> Any:
    """Registry text parsed as the profile value's type, so the comparison is typed."""
    if isinstance(value, bool):
        return str(text).strip().lower() in ("true", "1", "yes")
    if isinstance(value, int | float):
        try:
            return float(text)
        except ValueError:
            return text
    return text


def profile_settings(profile: str) -> dict[str, Any]:
    """The settings a profile writes (raises KeyError for an unknown profile)."""
    from bfs2.tracking.auto_tuner import TRACKING_PROFILES

    return {k: v for k, v in TRACKING_PROFILES[profile]["settings"].items() if not k.startswith("_")}


def apply_profile(profile: str, params: Mapping[str, Any], reason: str = "") -> ProfileSetup:
    """Write ``profile`` into every setting still at its registry default.

    A setting the user already changed is kept and listed in ``kept``. ``updates`` also
    records ``track_profile`` so the project is never re-resolved.
    """
    defaults = _registry_defaults()
    setup = ProfileSetup(profile=profile, reason=reason)
    for key, value in profile_settings(profile).items():
        if _is_default(params, key, value, defaults):
            if not same_setting(params.get(key), value):
                setup.updates[key] = value
        elif not same_setting(params.get(key), value):
            setup.kept[key] = params.get(key)
    setup.updates["track_profile"] = profile
    return setup


def tracking_profile_setup(metadata: Any, params: Mapping[str, Any]) -> ProfileSetup:
    """Decide and compute the profile for a run being set up. Pure: writes nothing.

    Only a project whose ``track_profile`` is ``auto`` (the default) is resolved; a
    project that already names a profile, or ``none``, gets no updates. The caller writes
    ``setup.updates`` (all registered CSV keys) to the project's parameters.
    """
    current = str(params.get("track_profile") or AUTO).strip().lower()
    if current == NONE:
        return ProfileSetup(profile=None, reason="track_profile is none: profiles are not applied automatically")
    if current != AUTO:
        return ProfileSetup(profile=current, reason=f"track_profile is already {current!r}")
    profile, reason = detect_tracking_profile(metadata, params)
    if profile is None:
        return ProfileSetup(profile=None, reason=reason)
    return apply_profile(profile, params, reason)


def profile_reverts(profile: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Rows that turn ``profile`` back off: every setting still at the profile's value

    returns to its registry default, and ``track_profile`` becomes ``none``. A setting the
    user has since changed is left alone.
    """
    defaults = _registry_defaults()
    out: dict[str, Any] = {
        key: defaults[key]
        for key, value in profile_settings(profile).items()
        if key in defaults and same_setting(params.get(key), value)
    }
    out["track_profile"] = NONE
    return out


def profile_kept(profile: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Settings of ``profile`` the user changed after it was applied: neither the profile's value nor the
    registry default. Turning the profile off leaves them where the user put them."""
    defaults = _registry_defaults()
    return {
        key: params.get(key)
        for key, value in profile_settings(profile).items()
        if key in defaults
        and not same_setting(params.get(key), value)
        and not _is_default(params, key, value, defaults)
    }


def read_profile_metadata(source: str | Path | None) -> dict[str, str]:
    """Instrument and acquisition-mode fields of a raw input, for :func:`detect_tracking_profile`.

    Reads one header: a CZI's metadata segment, or the OME-XML of a TIFF (the first one in
    a folder). Anything else, a remote URL, or an unreadable file returns ``{}`` -- the
    detector then has only ``dataset_modality`` to go on, which is the honest answer.
    """
    if not source:
        return {}
    path = Path(str(source))
    try:
        if path.is_dir():
            tiffs = sorted(p for p in path.iterdir() if p.suffix.lower() in (".tif", ".tiff"))
            return _tiff_profile_metadata(tiffs[0]) if tiffs else {}
        if path.suffix.lower() == ".czi" and path.is_file():
            return _czi_profile_metadata(path)
        if path.suffix.lower() in (".tif", ".tiff") and path.is_file():
            return _tiff_profile_metadata(path)
    except OSError as exc:
        logger.debug("read_profile_metadata(%s) failed: %s", source, exc)
    return {}


def _tiff_profile_metadata(path: Path) -> dict[str, str]:
    from bfs2.io.tiff_folder import read_tiff_ome_summary

    summary = read_tiff_ome_summary(path)
    return {k: v for k, v in summary.items() if k == "Microscope" or k.endswith("AcquisitionMode")}


def _czi_profile_metadata(path: Path) -> dict[str, str]:
    from xml.etree import ElementTree

    from bfs2.io.czi_timing import CZIByteSource, read_file_metadata_xml

    try:
        with CZIByteSource(str(path)) as source:
            root = ElementTree.fromstring(read_file_metadata_xml(source))
    except (ValueError, ElementTree.ParseError) as exc:
        logger.debug("CZI header of %s unreadable: %s", path, exc)
        return {}
    out: dict[str, str] = {}
    microscope = root.find(".//Instrument/Microscopes/Microscope")
    if microscope is not None:
        name = microscope.get("Name") or microscope.findtext("System") or ""
        if name.strip():
            out["Microscope"] = name.strip()
    channels = root.findall(".//Information/Image/Dimensions/Channels/Channel")
    for i, channel in enumerate(channels):
        mode = (channel.findtext("AcquisitionMode") or "").strip()
        if mode:
            out[f"Channel{i}.ZenAcquisitionMode"] = mode
    return out


def raw_input_for_profile(params: Mapping[str, Any]) -> str | None:
    """The raw input a project's ``raw`` row points at, resolving a file-list CSV to its first path."""
    raw = str(params.get("raw") or "").strip()
    if not raw:
        return None
    if raw.lower().endswith(".csv"):
        try:
            import pandas as pd

            df = pd.read_csv(raw)
            # The same columns, in the same order, that `bfs batch` reads a file list by.
            column = next((c for c in ("scene_path", "path", "file_path", "input_path") if c in df.columns), None)
            return str(df[column].iloc[0]) if column and len(df) else None
        except Exception as exc:  # noqa: BLE001 -- a broken file list must not take tracking set-up down
            logger.debug("raw_input_for_profile(%s) failed: %s", raw, exc)
            return None
    return raw
