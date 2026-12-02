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
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import IO, Any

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


def read_profile_metadata(source: str | PurePath | None) -> dict[str, str]:
    """Instrument and acquisition-mode fields of a raw input, for :func:`detect_tracking_profile`.

    Reads one header, wherever the input lives: a CZI's metadata segment, the OME-XML of a
    TIFF (the first one in a local folder), or an OME-Zarr store's root attributes and
    ``OME/METADATA.ome.xml`` (a path inside a store, such as a resolution level, is read at
    the store root). An ``s3://`` or ``http(s)://`` input is read in place, by byte range, so a
    file gets the same answer local or remote. Any other input, or a header that
    cannot be fetched or parsed, returns ``{}`` -- the detector then has only
    ``dataset_modality`` to go on, which is the honest answer.
    """
    if not source:
        return {}
    from bfs2.io.remote_file_utils import redact_url, unmangle_url, url_for_display

    # A URL that went through Path() arrives as "s3:/bucket/...", or "s3:\bucket\..." on Windows.
    text = unmangle_url(source.as_posix() if isinstance(source, PurePath) else str(source))
    try:
        shown = url_for_display(text)
    except ValueError:
        # urlsplit refuses a malformed URL ("https://[broken/..."): nothing can fetch it, and
        # the input is not logged because it may carry a presigned query.
        logger.debug("read_profile_metadata: input is not a well-formed URL")
        return {}
    try:
        return _read_profile_metadata(text)
    except (ValueError, SyntaxError) as exc:
        # The bytes arrived and are not a header BFS can parse -- a bad CZI segment, TIFF or
        # JSON document raises ValueError, malformed XML a ParseError (a SyntaxError).
        logger.debug("read_profile_metadata(%s): header unparseable: %s", shown, redact_url(repr(exc), text, shown))
    except Exception as exc:  # noqa: BLE001 -- a network or file error must not take run set-up down
        logger.debug("read_profile_metadata(%s): header not read: %s", shown, redact_url(repr(exc), text, shown))
    return {}


def _read_profile_metadata(source: str) -> dict[str, str]:
    from bfs2.io.formats import detect_file_type
    from bfs2.io.remote_file_utils import is_remote_url, open_remote_binary

    if is_remote_url(source):
        kind = detect_file_type(source.rstrip("/"))
        if kind == "czi":
            return _czi_profile_metadata(source)
        if kind in ("ome_tiff", "tiff"):
            with open_remote_binary(source, _REMOTE_TIFF_BLOCK_BYTES) as handle:
                return _tiff_profile_metadata(handle)
        remote_store = _remote_store_root(source)
        return _zarr_profile_metadata(_remote_store_reader(*remote_store)) if remote_store else {}
    path = Path(source)
    if path.is_dir():
        local_store = _local_store_root(path)
        if local_store is not None:
            return _zarr_profile_metadata(_local_store_reader(local_store))
        tiffs = sorted(p for p in path.iterdir() if p.suffix.lower() in (".tif", ".tiff"))
        return _tiff_profile_metadata(tiffs[0]) if tiffs else {}
    if path.suffix.lower() == ".czi" and path.is_file():
        return _czi_profile_metadata(path)
    if path.suffix.lower() in (".tif", ".tiff") and path.is_file():
        return _tiff_profile_metadata(path)
    return {}


#: fsspec block size for a remote TIFF: the first read holds the header and IFD 0, and an
#: OME-XML that embed_czi_metadata_in_tiffs.py appended at the end of the file costs one more.
_REMOTE_TIFF_BLOCK_BYTES = 1 << 20


def _tiff_profile_metadata(tiff: Path | IO[bytes]) -> dict[str, str]:
    import tifffile

    from bfs2.io.tiff_folder import _ome_xml_string

    with tifffile.TiffFile(tiff) as tif:
        xml = _ome_xml_string(tif)
    return _ome_xml_profile_fields(xml) if xml else {}


def _ome_xml_profile_fields(xml: str) -> dict[str, str]:
    """The instrument fields of an OME-XML document.

    ``Microscope@Model`` and the ``ChannelN.ZenAcquisitionMode`` annotations that
    ``scripts/embed_czi_metadata_in_tiffs.py`` writes, plus the source CZI's own microscope
    name and channel acquisition modes as Bio-Formats keeps them in its OriginalMetadata
    annotations. Bio-Formats maps neither to an OME field (its CZI reader takes the OME Model
    from ``Microscope/Manufacturer/Model``, and LatticeLightsheet is no OME AcquisitionMode),
    so a bioformats2raw OME-Zarr or a bfconvert OME-TIFF of lattice data records it only there.
    """
    import re
    from xml.etree import ElementTree

    from bfs2.io.tiff_folder import summarize_ome_xml

    out = {k: v for k, v in summarize_ome_xml(xml).items() if k == "Microscope" or k.endswith("AcquisitionMode")}
    for element in ElementTree.fromstring(xml).iterfind(".//{*}OriginalMetadata"):
        key = (element.findtext("{*}Key") or "").strip()
        value = (element.findtext("{*}Value") or "").strip()
        # Bio-Formats keys are the XML path, numbered: "Information|Instrument|Microscope|Name #1".
        parts = re.sub(r"\s+#\d+$", "", key).lower().split("|")
        if value and (parts[-1] == "acquisitionmode" or (parts[-1] in ("name", "system") and "microscope" in parts)):
            out[key] = value
    return out


#: Files that make a folder a zarr group or array: v3 ``zarr.json``, v2 ``.zgroup``/``.zattrs``/``.zarray``.
_ZARR_MARKERS = ("zarr.json", ".zgroup", ".zattrs", ".zarray")


def _remote_store_root(url: str) -> tuple[str, str] | None:
    """The OME-Zarr store a URL names or points inside, and the query its documents are read with, or None.

    ``.../x.ome.zarr/0?token=abc`` -> ``(".../x.ome.zarr", "token=abc")``. The ``.zarr`` suffix is
    looked for in the URL's path, so a query cannot hide it. An ``http(s)`` store reads every
    document with its query, which is what authorizes the read (a presigned or SAS token); other
    schemes authenticate from credentials and get none.
    """
    from urllib.parse import urlsplit, urlunsplit

    split = urlsplit(url)
    parts = urlunsplit((split.scheme, split.netloc, split.path, "", "")).rstrip("/").split("/")
    ends = [i for i, part in enumerate(parts) if part.lower().endswith(".zarr")]
    if not ends:
        return None
    return "/".join(parts[: ends[-1] + 1]), split.query if split.scheme in ("http", "https") else ""


def _local_store_root(path: Path) -> Path | None:
    """The OME-Zarr store a local folder is, or is inside, or None.

    A resolution level (``x.ome.zarr/0``) or a bioformats2raw series keeps neither the
    provenance block nor ``OME/``; the store root does. That is the nearest ``*.zarr`` folder
    at or above ``path``, or, for a store without the suffix, the outermost of the zarr
    folders ``path`` sits in.
    """

    def is_zarr_node(folder: Path) -> bool:
        return any((folder / marker).is_file() for marker in _ZARR_MARKERS)

    chain = (path, *path.parents)
    named = next((folder for folder in chain if folder.name.lower().endswith(".zarr")), None)
    if named is not None and is_zarr_node(named):
        return named
    root = None
    for folder in chain:
        if not is_zarr_node(folder):
            break
        root = folder
    return root


def _local_store_reader(root: Path) -> Callable[[str], bytes | None]:
    def read(name: str) -> bytes | None:
        file = root / name
        return file.read_bytes() if file.is_file() else None

    return read


def _remote_store_reader(url: str, query: str) -> Callable[[str], bytes | None]:
    import fsspec

    from bfs2.io.remote_file_utils import _s3_storage_options, url_for_display

    fs, root = fsspec.core.url_to_fs(url, **(_s3_storage_options() if url.startswith("s3://") else {}))
    suffix = f"?{query}" if query else ""

    def read(name: str) -> bytes | None:
        try:
            return fs.cat_file(f"{root}/{name}{suffix}")
        except (FileNotFoundError, PermissionError) as exc:
            # A public bucket without list access answers 403, not 404, for a key it does not hold.
            logger.debug("%s/%s: not in the store (%s)", url_for_display(url), name, type(exc).__name__)
            return None

    return read


def _zarr_profile_metadata(read: Callable[[str], bytes | None]) -> dict[str, str]:
    """The instrument an OME-Zarr store records, and nothing else.

    BFS's converter keeps the source CZI's microscope as ``bfs.instrument`` in the root
    attributes (under ``ome`` in a v3 ``zarr.json``, at the top of a v2 ``.zattrs``), and
    bioformats2raw writes the source's whole OME-XML to ``OME/METADATA.ome.xml``. A store that
    records neither has no instrument: the shape or voxel size of its arrays is not one.
    """
    import json

    document = read("zarr.json")
    if document is not None:
        group = json.loads(document)
        attrs = group.get("attributes") if isinstance(group, Mapping) else None
    else:
        document = read(".zattrs")
        attrs = json.loads(document) if document is not None else None
    out: dict[str, str] = {}
    if isinstance(attrs, Mapping):
        ome = attrs.get("ome")
        bfs = (ome.get("bfs") if isinstance(ome, Mapping) else None) or attrs.get("bfs")
        instrument = str(bfs.get("instrument") or "").strip() if isinstance(bfs, Mapping) else ""
        if instrument:
            out["Microscope"] = instrument
    xml = read("OME/METADATA.ome.xml")
    if xml is not None:
        for key, value in _ome_xml_profile_fields(xml.decode("utf-8")).items():
            out.setdefault(key, value)
    return out


def _czi_profile_metadata(path: str | Path) -> dict[str, str]:
    from xml.etree import ElementTree

    from bfs2.io.czi_timing import CZIByteSource, read_file_metadata_xml

    with CZIByteSource(str(path)) as source:
        root = ElementTree.fromstring(read_file_metadata_xml(source))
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
