"""Manifest, case sheet and lazy volume access for the napari tracking review (no Qt).

Generalized from the Fig 5 lattice curation viewer: a review is a CSV of cases (one point
in time and space each), one or more trackers' masks and ``tracking_data.json``, an image
and optional segmentation/comparison masks. Masks and images are read lazily, one z block
at a time, and are never modified; only the CSV's editable columns are written.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import tifffile

from bfs2.utils.xp import get_array_module

xp = get_array_module("numpy")

EDITABLE = (
    "verdict",
    "notes",
    "annotation_class",
    "confirmed_parent_track_id",
    "confirmed_daughter_track_ids",
    "previous_identity_track_id",
    "actual_division_timepoint",
)
CLASSES = (
    "",
    "real_division",
    "missing_parent_link",
    "continuation_relabel",
    "dropout_recovery",
    "segmentation_fragment",
    "merged_nuclei_split",
    "bead",
    "apoptotic_debris",
    "apoptosis",
    "left_field_of_view",
    "merged_into_neighbor",
    "genuinely_new_nucleus",
    "unsure",
)
_T_RE = re.compile(r"_T(\d+)")
_CTC_RE = re.compile(r"mask(\d+)\.tiff?", re.IGNORECASE)


@dataclass(frozen=True)
class TrackerSource:
    masks: Path
    tracking_json: Path


@dataclass(frozen=True)
class TrackReviewManifest:
    """Resolved review package; relative manifest paths are relative to the manifest."""

    path: Path
    cases: Path
    voxel_z_um: float
    voxel_xy_um: float
    image: Path
    image_pattern: str = "*_T*.tif*"
    image_channel: int = 0
    image_first_timepoint: int | None = None
    image_name: str = "image"
    trackers: dict[str, TrackerSource] = field(default_factory=dict)
    segmentation: Path | None = None
    segmentation_pattern: str = "*_cp_masks.tif*"
    compare: Path | None = None
    ctc_origin: int = 0
    classes: tuple[str, ...] = CLASSES

    @property
    def scale(self) -> tuple[float, float, float, float]:
        return (1.0, self.voxel_z_um, self.voxel_xy_um, self.voxel_xy_um)


def load_manifest(path: Path) -> TrackReviewManifest:
    """Read a review manifest JSON (see docs/track-review.md for the format)."""
    path = Path(path).expanduser().resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent

    def resolve(value: str) -> Path:
        candidate = Path(os.path.expanduser(value))
        return candidate if candidate.is_absolute() else base / candidate

    missing = {"cases", "voxel_z_um", "voxel_xy_um", "image", "trackers"} - set(raw)
    if missing:
        raise ValueError(f"{path.name} lacks {sorted(missing)}; see docs/track-review.md for the manifest format")
    if not raw["trackers"]:
        raise ValueError(f"{path.name} lists no trackers; add at least one under 'trackers'")
    trackers = {}
    for name, entry in raw["trackers"].items():
        if "masks" not in entry:
            raise ValueError(f"{path.name}: tracker {name!r} has no 'masks' folder")
        masks = resolve(entry["masks"])
        default_json = masks / "tracking_data.json"
        trackers[str(name)] = TrackerSource(
            masks, resolve(entry["tracking_json"]) if "tracking_json" in entry else default_json
        )
    image = raw["image"]
    segmentation = raw.get("segmentation") or {}
    compare = raw.get("compare") or {}
    voxel_z, voxel_xy = float(raw["voxel_z_um"]), float(raw["voxel_xy_um"])
    if not (voxel_z > 0 and voxel_xy > 0):
        raise ValueError(f"voxel_z_um and voxel_xy_um must be positive microns; got {voxel_z}, {voxel_xy}")
    return TrackReviewManifest(
        path=path,
        cases=resolve(raw["cases"]),
        voxel_z_um=voxel_z,
        voxel_xy_um=voxel_xy,
        image=resolve(image["path"]),
        image_pattern=image.get("pattern", "*_T*.tif*"),
        image_channel=int(image.get("channel", 0)),
        image_first_timepoint=None if image.get("first_timepoint") is None else int(image["first_timepoint"]),
        image_name=image.get("name", "image"),
        trackers=trackers,
        segmentation=resolve(segmentation["path"]) if segmentation else None,
        segmentation_pattern=segmentation.get("pattern", "*_cp_masks.tif*"),
        compare=resolve(compare["masks"]) if compare else None,
        ctc_origin=int(raw.get("ctc_origin", 0)),
        classes=("", *(str(c) for c in raw["classes"] if c)) if raw.get("classes") else CLASSES,
    )


def timepoint(path: Path | str, ctc_origin: int = 0) -> int:
    """Acquisition timepoint from ``..._T0123...`` or CTC ``mask000.tif`` (+ ``ctc_origin``)."""
    name = re.split(r"[\\/]", str(path))[-1]  # a CSV may hold Windows paths on Linux, or the reverse
    if match := _T_RE.search(name):
        return int(match[1])
    if match := _CTC_RE.fullmatch(name):
        return ctc_origin + int(match[1])
    raise ValueError(f"Filename has no _T<number> or CTC mask<number> timepoint: {path}")


def series(folder: Path, pattern: str, ctc_origin: int = 0) -> dict[int, Path]:
    """Map timepoint -> file for one position; a repeated timepoint means several positions."""
    result: dict[int, Path] = {}
    for path in sorted(folder.rglob(pattern)):
        if any("roi_viz" in part for part in path.relative_to(folder).parts):
            continue
        t = timepoint(path, ctc_origin)
        if t in result:
            raise ValueError(
                f"Two files for T{t} under {folder} ({result[t].name}, {path.name}); point at one position folder"
            )
        result[t] = path
    if not result:
        raise FileNotFoundError(f"No {pattern} files under {folder}")
    return result


def tracked_series(folder: Path, ctc_origin: int = 0) -> dict[int, Path]:
    """BFS ``*_tracked.tif`` masks, else CTC ``mask*.tif`` (in ``RES/`` when present)."""
    try:
        return series(folder, "*_tracked.tif", ctc_origin)
    except FileNotFoundError:
        return series(folder / "RES" if (folder / "RES").is_dir() else folder, "mask*.tif", ctc_origin)


def align_files(files: dict[int, Path], timepoints: list[int], name: str) -> list[Path]:
    missing = sorted(set(timepoints) - set(files))
    if missing:
        raise ValueError(
            f"{name} is missing timepoints {missing[:10]}{' ...' if len(missing) > 10 else ''}; it must cover every mask frame"
        )
    return [files[t] for t in timepoints]


def first_int(value: Any) -> int | None:
    for token in re.split(r"[,\s]+", str(value)):
        try:
            number = float(token)
        except ValueError:
            continue
        if xp.isfinite(number) and number.is_integer():
            return int(number)
    return None


def autosave_path(sheet: Path) -> Path:
    """Where the saves of a locked sheet go: one sibling file, which is its own autosave file."""
    return sheet if sheet.stem.endswith("_autosave") else sheet.with_name(sheet.stem + "_autosave.csv")


class AnnotationTable:
    """The case sheet. Only EDITABLE (and ``seg_label``) columns change; saves are atomic."""

    def __init__(self, path: Path, voxel_z_um: float, voxel_xy_um: float):
        self.path = Path(path)
        self.frame = pd.read_csv(self.path, dtype=str, keep_default_na=False)
        if self.frame.empty:
            raise ValueError(f"{self.path.name} has no case rows")
        self.coords = ("z_um", "y_um", "x_um") if "z_um" in self.frame else ("z", "y", "x")
        if missing := {"timepoint", *self.coords} - set(self.frame.columns):
            raise ValueError(
                f"{self.path.name} lacks columns {sorted(missing)}; cases need timepoint and z,y,x (voxels) or z_um,y_um,x_um"
            )
        for column in EDITABLE:
            if column not in self.frame:
                self.frame[column] = ""
        self.microns = xp.asarray([voxel_z_um, voxel_xy_um, voxel_xy_um])
        self.backed_up = False

    def position(self, index: int) -> tuple[int, Any]:
        """(timepoint, z/y/x in voxels) of a case row."""
        row = self.frame.iloc[index]
        where = f"{self.path.name} case {index + 1} (line {index + 2})"
        try:
            coords = xp.asarray([float(row[c]) for c in self.coords])
            t = float(row["timepoint"])
        except ValueError as error:
            if not "".join(row.astype(str)).strip():
                raise ValueError(f"{where} is an empty row; delete it from the sheet") from None
            raise ValueError(f"{where} has a non-numeric timepoint or coordinate: {error}") from None
        if self.coords[0] == "z_um":
            coords = coords / self.microns
        if not xp.isfinite(coords).all() or not (xp.isfinite(t) and t.is_integer()):
            raise ValueError(f"{where} has an invalid timepoint or position")
        return int(t), coords

    def save(self) -> Path:
        if not self.backed_up:
            backup = self.path.with_suffix(self.path.suffix + ".before-review.bak")
            if not backup.exists():
                shutil.copyfile(self.path, backup)
            self.backed_up = True
        descriptor, name = tempfile.mkstemp(prefix=self.path.stem, suffix=".tmp", dir=self.path.parent)
        os.close(descriptor)
        temporary = Path(name)
        try:
            self.frame.to_csv(temporary, index=False)
            try:
                temporary.replace(self.path)
            except PermissionError as error:
                # Windows: the sheet is open in Excel. Keep working in the one sibling file that
                # working_csv reopens; a second-level copy would hold verdicts no restart finds.
                alternate = autosave_path(self.path)
                if alternate == self.path:
                    raise PermissionError(
                        f"{self.path.name} is locked by another program (open in Excel?). "
                        "Close it there, then save again (Ctrl+S)"
                    ) from error
                temporary.replace(alternate)
                self.path = alternate
        finally:
            temporary.unlink(missing_ok=True)
        return self.path


def working_csv(cases: Path, annotations_file: Path | None) -> Path:
    """The sheet to edit: ``annotations_file`` (seeded from ``cases`` once), else ``cases`` itself.

    A ``<stem>_autosave.csv`` beside it (written when the sheet was locked) wins, so
    reopening never loses verdicts saved there.
    """
    target = annotations_file or cases
    if not target.exists():
        if not cases.exists():
            raise FileNotFoundError(f"No case sheet: {cases}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cases, target)
    autosave = autosave_path(target)
    return autosave if autosave.exists() else target


def image_shape(path: Path) -> tuple[tuple[int, ...], Any]:
    """Z,Y,X shape and dtype of one timepoint's stack, from its header (no pixel data)."""
    with tifffile.TiffFile(path) as image:
        page = image.pages[0]
        # tifffile, so every BFS output, records the stack's shape in the first page. Reading it there
        # avoids walking the directory of every plane (0.3 s against 0.01 s per 702-plane lattice stack);
        # a stack cut short while it was written is still refused when its planes are read.
        try:
            shape = tuple(int(n) for n in json.loads(page.description)["shape"])
        except (ValueError, KeyError, TypeError):
            shape = ()
        dtype = page.dtype
        if len(shape) != 3 or shape[1:] != page.shape:
            shape, dtype = image.series[0].shape, image.series[0].dtype
    if len(shape) != 3:
        raise ValueError(f"Expected a Z,Y,X stack per timepoint; found shape {shape}: {path}")
    return tuple(shape), xp.dtype(dtype)


class TiffSeries:
    """(T, Z, Y, X) view over per-timepoint TIFFs that decodes only the requested z pages.

    Every file's header is read once here (no pixels): the frames must share one Z,Y,X shape,
    and the dtype is promoted over all of them, because a tracked-mask series is uint16 until
    an id passes 65535 and uint32 after.
    """

    def __init__(self, files: list[Path]):
        self.files = list(files)
        with ThreadPoolExecutor(max_workers=8) as pool:  # the opens are latency-bound
            headers = list(pool.map(image_shape, self.files))
        spatial = headers[0][0]
        for path, (shape, _) in zip(self.files, headers, strict=True):
            if shape != spatial:
                raise ValueError(
                    f"{path} is {shape}; {self.files[0].name} is {spatial}. "
                    "Every timepoint of a layer must have the same Z,Y,X shape"
                )
        dtypes = {dtype for _, dtype in headers}
        self.dtype = xp.result_type(*dtypes)
        if self.dtype.kind == "f" and all(dtype.kind in "iu" for dtype in dtypes):
            raise ValueError(
                f"{self.files[0].parent} mixes {sorted(str(d) for d in dtypes)} frames; no integer type holds "
                "them all, and labels must not become floats. Write the frames in one integer type"
            )
        self.shape = (len(self.files), *spatial)
        self.ndim = 4

    def __getitem__(self, key: tuple[slice, ...]) -> Any:
        if not isinstance(key, tuple) or len(key) != 4 or not all(isinstance(k, slice) for k in key):
            raise ValueError("TiffSeries blocks need four slice indices")
        indices = [range(*k.indices(s)) for k, s in zip(key, self.shape, strict=True)]
        result = xp.empty(tuple(len(v) for v in indices), dtype=self.dtype)
        if not result.size:
            return result
        for i, t in enumerate(indices[0]):
            with tifffile.TiffFile(self.files[t]) as image:
                first = image.series[0]
                if tuple(first.shape) != self.shape[1:] or not xp.can_cast(first.dtype, self.dtype):
                    raise ValueError(
                        f"{self.files[t]} has shape {first.shape} {first.dtype}; expected {self.shape[1:]} {self.dtype}"
                    )
                if len(first.pages) == self.shape[1]:
                    for j, z in enumerate(indices[1]):
                        result[i, j] = first.pages[z].asarray()[key[2], key[3]]
                else:  # one page holding the whole volume
                    result[i] = first.asarray()[key[1], key[2], key[3]]
        return result

    def lazy(self) -> Any:
        import dask.array as da

        return da.from_array(self, chunks=(1, 16, self.shape[2], self.shape[3]), asarray=False, fancy=False, name=False)


def lineage(path: Path, origin: int) -> tuple[Any, dict[int, list[int]], dict[tuple[int, int], dict]]:
    """napari Tracks rows (time relative to ``origin``), parent graph, and (t, track) records."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows: list[list[float]] = []
    graph: dict[int, set[int]] = {}
    records: dict[tuple[int, int], dict] = {}
    valid = {int(t) for t, values in raw["tracks"].items() if values}
    for tid, values in raw["tracks"].items():
        tid = int(tid)
        for record in sorted(values, key=lambda r: int(r["timepoint"])):
            t = int(record["timepoint"])
            rows.append([tid, t - origin, *record["centroid"]])
            records[t, tid] = record
            for child in record.get("children_ids") or []:
                if int(child) in valid:
                    graph.setdefault(int(child), set()).add(tid)
    if not rows:
        raise ValueError(f"{path} has no track points")
    return xp.asarray(rows, dtype=float), {k: sorted(v) for k, v in graph.items()}, records


def case_tracker(row: Any, available: list[str] | dict) -> str:
    """The tracker a row belongs to; its IDs and mask labels are only valid in that tracker."""
    names = list(available)
    tag = str(row.get("tracker", "")).strip() or (names[0] if len(names) == 1 else "")
    if tag not in available:
        raise ValueError(
            f"Case tracker {tag!r} is not in the manifest; trackers: {names}. Multi-tracker sheets need a 'tracker' column"
        )
    return tag


def display_label(row: Any, records: dict, time: int | None = None) -> int:
    """Mask label to select: the row's ``mask_label`` at its own frame, else the track's label at ``time``."""
    t = int(float(row["timepoint"])) if time is None else int(time)
    if t == int(float(row["timepoint"])) and (label := first_int(row.get("mask_label", ""))):
        return label
    for token in re.split(r"[,\s]+", str(row.get("track_ids", ""))):
        tid = first_int(token)
        if tid is not None and (record := records.get((t, tid))):
            return int(record.get("mask_label", tid))
    return first_int(row.get("track_ids", "")) or 0


@dataclass
class TrackReviewData:
    """Everything the viewer needs, validated against the masks' frames and shape."""

    manifest: TrackReviewManifest
    table: AnnotationTable
    times: list[int]
    shape: tuple[int, ...]
    masks: dict[str, TiffSeries]
    image: Any  # TiffSeries, or a lazy (T, Z, Y, X) array (OME-Zarr)
    segmentation: TiffSeries | None
    compare: TiffSeries | None
    tracks: dict[str, tuple[Any, dict, dict]]
    warnings: list[str] = field(default_factory=list)


def _run_folder(path: Path | str) -> tuple[str, ...]:
    """The last two folder names holding a mask file (e.g. ``pr777_lattice/stitched_with_metadata_S0``)."""
    parts = [p for p in re.split(r"[\\/]", str(path)) if p]
    return tuple(parts[-3:-1])


def _image_layer(manifest: TrackReviewManifest, times: list[int], shape: tuple[int, ...]) -> Any:
    if (
        manifest.image.suffix.lower() == ".zarr"
        or (manifest.image / "zarr.json").exists()
        or (manifest.image / ".zattrs").exists()
    ):
        from bfs2.visualization.zarr_loaders import load_zarr_channel

        array = load_zarr_channel(str(manifest.image), manifest.image_channel)
        first = times[0] if manifest.image_first_timepoint is None else manifest.image_first_timepoint
        start, stop = times[0] - first, times[-1] - first + 1
        if start < 0 or stop > array.shape[0]:
            raise ValueError(
                f"{manifest.image.name} holds T{first}-T{first + array.shape[0] - 1}; masks need T{times[0]}-T{times[-1]} (set image.first_timepoint)"
            )
        if tuple(array.shape[1:]) != shape:
            raise ValueError(f"{manifest.image.name} is {tuple(array.shape[1:])} per frame; masks are {shape}")
        return array[start:stop]
    files = align_files(series(manifest.image, manifest.image_pattern), times, "image")
    if image_shape(files[0])[0] != shape:
        raise ValueError(f"image is {image_shape(files[0])[0]} per frame; masks are {shape}")
    return TiffSeries(files)


def load_review(manifest: TrackReviewManifest, annotations_file: Path | None = None) -> TrackReviewData:
    """Resolve and cross-check every layer and case without starting Qt."""
    masks_by_tracker = {name: tracked_series(src.masks, manifest.ctc_origin) for name, src in manifest.trackers.items()}
    first_name, first = next(iter(masks_by_tracker.items()))
    times = sorted(first)
    if times != list(range(times[0], times[-1] + 1)):
        gaps = sorted(set(range(times[0], times[-1] + 1)) - set(times))
        raise ValueError(f"{first_name} masks skip timepoints {gaps[:10]}; review a complete run")
    shape = image_shape(first[times[0]])[0]
    masks = {}
    for name, files in masks_by_tracker.items():
        if sorted(files) != times:
            raise ValueError(
                f"{name} masks cover T{min(files)}-T{max(files)}; {first_name} covers T{times[0]}-T{times[-1]}. Trackers must share frames"
            )
        aligned = align_files(files, times, f"{name} masks")
        if image_shape(aligned[0])[0] != shape:
            raise ValueError(f"{name} masks are {image_shape(aligned[0])[0]}; {first_name} masks are {shape}")
        masks[name] = TiffSeries(aligned)
    image = _image_layer(manifest, times, shape)

    def label_layer(files: dict[int, Path], name: str) -> TiffSeries:
        aligned = align_files(files, times, name)
        if image_shape(aligned[0])[0] != shape:
            raise ValueError(f"{name} are {image_shape(aligned[0])[0]} per frame; masks are {shape}")
        return TiffSeries(aligned)

    segmentation = compare = None
    if manifest.segmentation:
        segmentation = label_layer(
            series(manifest.segmentation, manifest.segmentation_pattern, manifest.ctc_origin), "segmentation"
        )
    if manifest.compare:
        compare = label_layer(tracked_series(manifest.compare, manifest.ctc_origin), "comparison masks")
    tracks = {}
    for name, src in manifest.trackers.items():
        if not src.tracking_json.exists():
            raise FileNotFoundError(
                f"No tracking JSON for {name}: {src.tracking_json} (set trackers.{name}.tracking_json)"
            )
        tracks[name] = lineage(src.tracking_json, times[0])
    table = AnnotationTable(working_csv(manifest.cases, annotations_file), manifest.voxel_z_um, manifest.voxel_xy_um)
    for i in range(len(table.frame)):
        t, coords = table.position(i)
        if t not in first or any(not 0 <= c < s for c, s in zip(coords, shape, strict=True)):
            raise ValueError(
                f"Case row {i + 1} (T{t}, z/y/x {coords.round(1).tolist()}) is outside T{times[0]}-T{times[-1]} or the {shape} volume"
            )
        case_tracker(table.frame.iloc[i], masks)
    # Track IDs belong to one run: a sheet whose open_mask paths name another run folder
    # would select unrelated labels without any error.
    warnings = []
    for name, mask_series in masks.items():
        rows = table.frame[[case_tracker(r, masks) == name for _, r in table.frame.iterrows()]]
        expected = _run_folder(mask_series.files[0])
        # Rows of this run do not vouch for the others: every other run named is reported.
        others = {_run_folder(v) for v in rows.get("open_mask", []) if str(v).strip()} - {expected}
        if others:
            warnings.append(
                f"{name}: the sheet's open_mask paths name {'; '.join('/'.join(n) for n in sorted(others))}, "
                f"not {'/'.join(expected)}. Track IDs differ between runs; check those rows belong to this run."
            )
    return TrackReviewData(manifest, table, times, shape, masks, image, segmentation, compare, tracks, warnings)
