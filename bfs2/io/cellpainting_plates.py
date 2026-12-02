"""Cell Painting plate exports: one 2-D TIFF per channel per imaged site.

Two layouts are read into one site table (:class:`PlateSites`):

* a CellProfiler **LoadData CSV** (the cpg0016 / JUMP layout): one row per site with
  ``Metadata_Source/Batch/Plate/Well/Site`` and, per channel, either
  ``FileName_Orig<Ch>`` + ``PathName_Orig<Ch>`` or a ``URL_Orig<Ch>`` (an
  ``s3://`` URL into the Cell Painting Gallery, remapped onto a local mirror);
* a **folder** of per-channel TIFFs whose filenames carry well, site and channel,
  matched by a regex (:data:`FOLDER_PATTERNS`).

A site is BFS's multi-channel image: each channel is read as ``(Z, Y, X)``, and a 2-D
TIFF is the one-plane case, exactly as it flows through every stage today. A z-stack
stored as one TIFF per plane (3-D Cell Painting, S-BIAD2254) lists its planes in z order
in the channel's cell, joined by :data:`PLANE_SEPARATOR`. :func:`write_plate_scenes`
lays the sites out as BFS scene folders (one per site, linked rather than copied
where the filesystem allows; a multi-plane channel is written as one ``(Z, Y, X)`` TIFF)
and writes ``plate_sites.csv``, the table ``feat_plate_metadata_csv`` points at to put
the plate columns on every object.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from ..utils.path_utils import is_url_path, win_safe_path
from .plate_metadata import PLATE_COLUMNS, normalize_well, site_scene_id

logger = logging.getLogger(__name__)

# The five Cell Painting stains, in the order JUMP numbers them (C01..C05). DNA is
# first so channel 0 is the nuclear stain segmentation reads by default.
CELLPAINTING_CHANNELS: tuple[str, ...] = ("DNA", "ER", "RNA", "AGP", "Mito")

PLATE_SITES_FILENAME = "plate_sites.csv"

# Joins the per-plane files of one channel of one site, in z order, inside a table cell
# (a LoadData ``FileName_Orig<Ch>`` / ``URL_Orig<Ch>`` value, or a PlateSites channel cell).
PLANE_SEPARATOR = "|"

# Filename presets for the folder layout. Each needs a ``site`` and a ``channel``
# group and either a ``well`` group or ``row`` + ``col`` groups; ``plate`` is optional.
FOLDER_PATTERNS: dict[str, str] = {
    # cpg0016 / Phenix export: 110000293081_A01_T0001F001L01A01Z01C01.tif
    "jump_cpg0016": (
        r"^(?P<plate>[^_]+)_(?P<well>[A-Za-z]{1,2}\d{1,3})_T\d+F(?P<site>\d+)L\d+A\d+Z\d+C(?P<channel>\d+)\.tiff?$"
    ),
    # Harmony / Opera export: r01c01f01p01-ch1sk1fk1fl1.tiff
    "harmony": r"^r(?P<row>\d+)c(?P<col>\d+)f(?P<site>\d+)p\d+-ch(?P<channel>\d+)\w*\.tiff?$",
}

_ORIG_COLUMN_RE = re.compile(r"^(?P<kind>FileName|PathName|URL)_Orig(?P<channel>\w+)$")


@dataclass
class PlateSites:
    """Imaged sites of a plate: one row per site.

    ``table`` has the :data:`~bfs2.io.plate_metadata.PLATE_COLUMNS` (text) and one
    column per entry of ``channels`` holding that channel's absolute TIFF path, or, for a
    z-stack stored as one file per plane, the plane paths in z order joined by
    :data:`PLANE_SEPARATOR`.
    """

    table: pd.DataFrame
    channels: list[str]

    def plane_paths(self, index: int, channel: str) -> list[str]:
        """The files of ``channel`` at site row ``index``, one per z-plane (one for a 2-D site)."""
        return str(self.table.at[index, channel]).split(PLANE_SEPARATOR)

    def __len__(self) -> int:
        return len(self.table)

    def scene_ids(self) -> list[str]:
        return [
            site_scene_id(p, w, s)
            for p, w, s in zip(
                self.table["Metadata_Plate"], self.table["Metadata_Well"], self.table["Metadata_Site"], strict=True
            )
        ]

    def select(self, wells: Iterable[str] | None = None, sites: Iterable[object] | None = None) -> PlateSites:
        """The sites in ``wells`` (any spelling, ``A1`` or ``A01``) and ``sites``."""
        mask = pd.Series(True, index=self.table.index)
        if wells:
            wanted = {normalize_well(w) for w in wells}
            mask &= self.table["Metadata_Well"].isin(wanted)
        if sites:
            mask &= self.table["Metadata_Site"].isin({str(s) for s in sites})
        return PlateSites(self.table[mask].reset_index(drop=True), list(self.channels))


def gallery_url_to_local(url: str, image_root: str | Path) -> Path:
    """Map a Cell Painting Gallery URL onto a local mirror.

    Gallery URLs are ``s3://<bucket>/<project>/<rest>`` (or the https forms of it);
    the mirror holds ``<rest>`` under ``image_root``
    (``s3://cellpainting-gallery/cpg0016-jump/source_6/images/...`` ->
    ``<image_root>/source_6/images/...``).
    """
    parsed = urlparse(url)
    parts = [p for p in parsed.path.split("/") if p]
    host = parsed.netloc.lower()
    if parsed.scheme == "s3" or (".s3." in host or ".s3-" in host):
        parts = parts[1:]  # s3://<bucket>/ or https://<bucket>.s3.<region>.amazonaws.com/: drop the project
    else:
        parts = parts[2:]  # path style, https://<host>/<bucket>/<project>/...: drop bucket and project
    if not parts:
        raise ValueError(f"Cannot map {url!r} onto a local mirror: it has no path below the project.")
    return Path(image_root).joinpath(*parts)


def _resolve_image_path(value: str, image_root: str | Path | None) -> Path:
    if is_url_path(value):
        if image_root is None:
            raise ValueError(
                f"LoadData path {value!r} is a URL. Pass image_root, the local mirror of the gallery project "
                "(e.g. E:\\cellpainting\\cpg0016), so it can be read from disk."
            )
        return gallery_url_to_local(value, image_root)
    return Path(value)


def _choose_channels(available: Sequence[str], channels: Sequence[str] | None) -> list[str]:
    if channels:
        missing = [c for c in channels if c not in available]
        if missing:
            raise ValueError(f"Channels {missing} are not in this plate; it has {list(available)}.")
        return list(channels)
    standard = [c for c in CELLPAINTING_CHANNELS if c in available]
    return standard or sorted(available)


def _check_files_exist(table: pd.DataFrame, channels: Sequence[str], source: object) -> None:
    missing = [
        p
        for c in channels
        for cell in table[c]
        for p in cell.split(PLANE_SEPARATOR)
        if not Path(win_safe_path(p)).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image files listed by {source} are missing (e.g. {missing[:3]}). "
            "Fetch them, restrict to wells that are present, or pass verify=False to skip this check."
        )


def read_load_data_csv(
    csv_path: str | Path,
    *,
    image_root: str | Path | None = None,
    channels: Sequence[str] | None = None,
    verify: bool = True,
) -> PlateSites:
    """Read a CellProfiler LoadData CSV (one row per site) into a :class:`PlateSites`.

    ``channels`` picks and orders the channels (default: the Cell Painting stains in
    :data:`CELLPAINTING_CHANNELS` order, so Brightfield planes are left out).
    ``image_root`` maps ``URL_Orig*`` / URL ``PathName_Orig*`` values onto a local
    mirror (:func:`gallery_url_to_local`). With ``verify`` every file must exist.
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(win_safe_path(csv_path), dtype="string", keep_default_na=False, na_values=[""])
    missing = [c for c in ("Metadata_Plate", "Metadata_Well", "Metadata_Site") if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is not a LoadData CSV: it has no {', '.join(missing)} column.")

    by_channel: dict[str, dict[str, str]] = {}
    for col in df.columns:
        m = _ORIG_COLUMN_RE.match(col)
        if m:
            by_channel.setdefault(m.group("channel"), {})[m.group("kind")] = col
    available = [ch for ch, kinds in by_channel.items() if "URL" in kinds or {"FileName", "PathName"} <= kinds.keys()]
    if not available:
        raise ValueError(
            f"{csv_path} has no per-channel image columns (FileName_Orig<Ch> + PathName_Orig<Ch>, or URL_Orig<Ch>)."
        )
    chosen = _choose_channels(available, channels)

    table = pd.DataFrame({c: df[c] if c in df.columns else pd.NA for c in PLATE_COLUMNS}).astype("string")
    table["Metadata_Well"] = table["Metadata_Well"].map(normalize_well, na_action="ignore").astype("string")
    for ch in chosen:
        kinds = by_channel[ch]
        if {"FileName", "PathName"} <= kinds.keys():
            values = [
                PLANE_SEPARATOR.join(
                    str(_resolve_image_path(str(d).rstrip("/\\") + "/" + name, image_root))
                    for name in str(f).split(PLANE_SEPARATOR)
                )
                for d, f in zip(df[kinds["PathName"]], df[kinds["FileName"]], strict=True)
            ]
        else:
            values = [
                PLANE_SEPARATOR.join(str(_resolve_image_path(u, image_root)) for u in str(cell).split(PLANE_SEPARATOR))
                for cell in df[kinds["URL"]]
            ]
        table[ch] = values
    if table.duplicated(subset=["Metadata_Plate", "Metadata_Well", "Metadata_Site"]).any():
        raise ValueError(f"{csv_path} lists the same plate/well/site more than once.")
    if verify:
        _check_files_exist(table, chosen, csv_path)
    return PlateSites(table, chosen)


def _row_letters(row: int) -> str:
    """1 -> A, 26 -> Z, 27 -> AA (1536-well plates have 32 rows)."""
    letters = ""
    while row > 0:
        row, rem = divmod(row - 1, 26)
        letters = chr(ord("A") + rem) + letters
    return letters


def scan_site_folder(
    folder: str | Path,
    *,
    pattern: str = "jump_cpg0016",
    channel_names: Sequence[str] | None = None,
    plate: str | None = None,
    source: str | None = None,
    batch: str | None = None,
) -> PlateSites:
    """Read a folder of one-TIFF-per-channel-per-site images into a :class:`PlateSites`.

    ``pattern`` is a :data:`FOLDER_PATTERNS` name or a regex with the groups described
    there. ``channel_names`` names the channel numbers in ascending order (default
    ``ch<N>``). ``plate`` is required when the filenames do not carry it.
    """
    folder = Path(folder)
    regex = re.compile(FOLDER_PATTERNS.get(pattern, pattern))
    names = set(regex.groupindex)
    if not {"site", "channel"} <= names or not ({"well"} <= names or {"row", "col"} <= names):
        raise ValueError(
            f"Filename pattern {regex.pattern!r} needs 'site' and 'channel' groups and either 'well' or 'row' + 'col'."
        )
    records = []
    for f in sorted(folder.iterdir()):
        m = regex.match(f.name) if f.is_file() else None
        if not m:
            continue
        g = m.groupdict()
        well = g["well"] if g.get("well") else f"{_row_letters(int(g['row']))}{int(g['col'])}"
        records.append(
            {
                "plate": g.get("plate") or plate,
                "well": normalize_well(well),
                "site": str(int(g["site"])),
                "channel": int(g["channel"]),
                "path": str(f),
            }
        )
    if not records:
        raise ValueError(f"No file in {folder} matches the filename pattern {regex.pattern!r}.")
    found = pd.DataFrame(records)
    if found["plate"].isna().any():
        raise ValueError(f"Filenames in {folder} carry no plate barcode; pass plate=<barcode>.")
    numbers = sorted(found["channel"].unique())
    if channel_names is not None and len(channel_names) != len(numbers):
        raise ValueError(
            f"{len(channel_names)} channel names given for {len(numbers)} channels ({numbers}) in {folder}."
        )
    labels = list(channel_names) if channel_names is not None else [f"ch{n}" for n in numbers]
    found["channel"] = found["channel"].map(dict(zip(numbers, labels, strict=True)))
    if found.duplicated(subset=["plate", "well", "site", "channel"]).any():
        raise ValueError(f"{folder} holds more than one file for the same plate/well/site/channel.")
    wide = found.pivot(index=["plate", "well", "site"], columns="channel", values="path").reset_index()
    incomplete = wide[labels].isna().any(axis=1)
    if incomplete.any():
        raise ValueError(
            f"{int(incomplete.sum())} sites in {folder} are missing a channel "
            f"(e.g. {wide.loc[incomplete, ['well', 'site']].head(3).to_dict('records')})."
        )
    wide["_site_num"] = wide["site"].astype(int)
    wide = wide.sort_values(["plate", "well", "_site_num"], ignore_index=True)
    table = pd.DataFrame(
        {
            "Metadata_Source": source,
            "Metadata_Batch": batch,
            "Metadata_Plate": wide["plate"],
            "Metadata_Well": wide["well"],
            "Metadata_Site": wide["site"],
        }
    ).astype("string")
    for label in labels:
        table[label] = wide[label].astype(str)
    return PlateSites(table, labels)


def _read_plane(path: str) -> np.ndarray:
    import tifffile

    data = np.asarray(tifffile.imread(win_safe_path(path)))
    while data.ndim > 2 and data.shape[0] == 1:
        data = data[0]
    if data.ndim != 2:
        raise ValueError(f"{path} is not a 2-D image (shape {data.shape}).")
    return data


def _read_channel(sites: PlateSites, index: int, channel: str) -> np.ndarray:
    """One channel of one site as ``(Z, Y, X)``: one plane per file, in the cell's z order."""
    planes = [_read_plane(p) for p in sites.plane_paths(index, channel)]
    shapes = {p.shape for p in planes}
    if len(shapes) != 1:
        raise ValueError(f"Planes of {channel} at site {index} differ in shape: {sorted(shapes)}.")
    return np.stack(planes)


def load_site_image(sites: PlateSites, index: int) -> np.ndarray:
    """One site as a ``(C, Z, Y, X)`` array, channels in ``sites.channels`` order.

    ``Z`` is 1 for a 2-D plate and the number of listed planes for a z-stack.
    """
    volumes = [_read_channel(sites, index, ch) for ch in sites.channels]
    shapes = {v.shape for v in volumes}
    if len(shapes) != 1:
        raise ValueError(f"Channels of site {index} differ in shape: {sorted(shapes)}.")
    return np.stack(volumes)


def _place(src: Path, dst: Path, link: bool) -> bool:
    """Hard-link ``src`` to ``dst``, or copy it; returns whether it linked."""
    if dst.exists():
        dst.unlink()
    if link:
        try:
            os.link(win_safe_path(src), win_safe_path(dst))
            return True
        except OSError:
            pass
    shutil.copyfile(win_safe_path(src), win_safe_path(dst))
    return False


def _write_stack(volume: np.ndarray, dst: Path) -> None:
    """Write a ``(Z, Y, X)`` channel volume as one TIFF (a z-stack stored per plane has no file to copy)."""
    import tifffile

    if dst.exists():
        dst.unlink()
    tifffile.imwrite(win_safe_path(dst), volume, compression="zlib", photometric="minisblack")


def write_plate_scenes(sites: PlateSites, raw_dir: str | Path, *, link: bool = False) -> Path:
    """Lay ``sites`` out as BFS scene folders and write the plate's filelist.

    Each site becomes ``<raw_dir>/<scene_id>/<scene_id>_C<i>_T0001.tif`` (``i`` the
    position in ``sites.channels``), the layout preprocessing writes and every stage
    reads; ``raw_dir`` is normally ``<project>/preprocessed/Raw``. Files are copied;
    ``link`` hard-links them instead where the filesystem allows it, which saves the
    copy but shares the source files with a stage output folder, so anything that later
    rewrites ``raw_dir`` in place would rewrite the source images too. A channel stored
    as one file per z-plane is read and written as a single ``(Z, Y, X)`` TIFF instead.

    Returns the path of ``<raw_dir>/plate_sites.csv``: one row per site with ``path``
    (``<raw_dir>/<plate>_<well>_site<site>``, the stem the scene folder is named from)
    and ``scene_index`` 0, so ``bfs batch --dataset_csv`` runs it with preprocessing
    skipped, plus ``scene_id``, the plate columns and ``channel_names``, so
    ``feat_plate_metadata_csv`` takes the same file.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    scene_ids = sites.scene_ids()
    linked = stacked = 0
    for i, scene_id in enumerate(scene_ids):
        scene_dir = raw_dir / scene_id
        scene_dir.mkdir(exist_ok=True)
        for c, ch in enumerate(sites.channels):
            dst = scene_dir / f"{scene_id}_C{c}_T0001.tif"
            if len(sites.plane_paths(i, ch)) > 1:
                _write_stack(_read_channel(sites, i, ch), dst)
                stacked += 1
            else:
                linked += _place(Path(sites.table.at[i, ch]), dst, link)
    total = len(scene_ids) * len(sites.channels) - stacked
    if link and linked < total:
        logger.warning(
            "Copied %d of %d plate images: the filesystem refused hard links (another volume, or one "
            "without them such as exFAT).",
            total - linked,
            total,
        )
    out = pd.DataFrame(
        {
            "path": [str(raw_dir / scene_id.removesuffix("_S0")) for scene_id in scene_ids],
            "scene_index": 0,
            "selected": True,
            "scene_id": scene_ids,
        }
    )
    for col in PLATE_COLUMNS:
        out[col] = sites.table[col].to_numpy()
    out["channel_names"] = ",".join(sites.channels)
    path = raw_dir / PLATE_SITES_FILENAME
    out.to_csv(win_safe_path(path), index=False, lineterminator="\n")
    logger.info("Wrote %d plate sites (%d channels) to %s", len(out), len(sites.channels), raw_dir)
    return path
