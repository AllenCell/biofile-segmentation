"""Structure-mask (MegaSeg / SubCellSeg / Nellie) metrics for BFS2 feature extraction.

Structure masks live in ``segmented/<input folder>_<kind>/<scene>/`` (see
:func:`bfs2.segmentation.structure_segmentation.structure_output_dirs`):
``*_megaseg_masks.tif`` and ``*_subcellseg_masks.tif`` (binary), ``*_nellie_organelle_masks.tif`` and
``*_nellie_branch_masks.tif`` (instance labels). Older runs' ``*_nellie_masks.tif``
and masks saved next to the nuclei/cell masks are still read. Masks are keyed by
the real FL channel they were segmented from.

Two tables come out of :func:`measure_structure_for_scene`:

* **Per compartment object** (merged into the nuclei/cell feature table), for
  every compartment and structure channel:

  - *semantic* (all structure voxels, instances ignored): volume in voxels and
    µm³, fraction of the compartment object, and the structure channel's own
    intensity inside ``structure ∩ compartment`` (mean/std/min/max/sum), read
    from the preprocessed image the masks were segmented from;
  - *instances*: how many structure objects the compartment object owns and
    their aggregated shape/intensity (volume mean/median/std/min/max/sum,
    surface area sum, mean sphericity and elongation, mean object intensity).

* **Per structure object** — one row per structure instance, one-to-many with
  the nuclei/cells: size, shape, intensity, and the id of the object that
  encloses it in each compartment (``parent_<compartment>_id``, 0 when none).
  Measured on the instance masks before tracking, like the nuclei table: the
  features step writes one table per engine and channel keyed ``scene_id,
  timepoint, object_id`` (``object_id`` = the instance label), and tracks join
  through ``object_id_to_track_id.csv`` in ``tracked/<masks>_tracked/<scene>_C<ch>/``;
  when that table exists the rows carry its ``track_id`` and ``lineage_id``.

A MegaSeg or SubCellSeg mask is binary, so its instances are its 3-D connected components
(face connectivity). An instance belongs to the compartment object it overlaps
most (ties go to the lowest id), not the one under its centroid.

Nellie's own feature tables (``seg_nellie_features``) are gathered per scene by
:func:`collect_nellie_feature_tables`.

Output columns follow ``struct_<method>_C<ch>_<metric>_<compartment>`` so the
classifier can consume them like any other per-object feature. Physical
measurements (µm, µm², µm³, sphericity, elongation) need ``voxel_xy_um`` and
``voxel_z_um`` and are omitted without them.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

from bfs2.segmentation.structure_segmentation import NELLIE_FEATURE_LEVELS, structure_tracked_dir
from bfs2.utils.channel_naming import parse_channel_index
from bfs2.utils.folder_naming import is_main_features_table
from bfs2.utils.path_utils import win_safe_path

logger = logging.getLogger(__name__)

_TP_RE = re.compile(r"_T(\d+)")
STRUCTURE_MASK_SUFFIXES = {
    "megaseg": "_megaseg_masks",
    "subcellseg": "_subcellseg_masks",
    "nellie_organelle": "_nellie_organelle_masks",
    "nellie_branch": "_nellie_branch_masks",
    "nellie": "_nellie_masks",  # runs before the organelle/branch split: one level per file
}


def _tp_of(name: str) -> int | None:
    m = _TP_RE.search(name)
    return int(m.group(1)) if m else None


def _ch_of(name: str) -> int | None:
    return parse_channel_index(name)


def _load_zyx(path: Path) -> np.ndarray:
    arr = np.asarray(tifffile.imread(str(path)))
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def discover_structure_masks(scene_dirs: Path | Sequence[Path]) -> dict[str, dict[tuple[int, int], Path]]:
    """Map method -> {(channel, timepoint): mask_path} across ``scene_dirs``.

    ``scene_dirs`` is in priority order. Each method's masks come from the FIRST
    folder that holds any of them, never a mix: two runs of the same engine on
    different inputs must not interleave timepoints.
    """
    if isinstance(scene_dirs, (str, Path)):
        scene_dirs = [Path(scene_dirs)]
    found: dict[str, dict[tuple[int, int], Path]] = {}
    for method, suffix in STRUCTURE_MASK_SUFFIXES.items():
        for scene_dir in scene_dirs:
            if not scene_dir.exists():
                continue
            by_key: dict[tuple[int, int], Path] = {}
            for f in sorted(scene_dir.glob(f"*{suffix}.tif")) + sorted(scene_dir.glob(f"*{suffix}.tiff")):
                ch = _ch_of(f.name)
                tp = _tp_of(f.name)
                if ch is None:
                    continue
                by_key[(ch, tp if tp is not None else 0)] = f
            if by_key:
                found[method] = by_key
                break
    return found


def structure_scene_dirs(segmented_root: Path, scene: str | None, preferred_input: str | None = None) -> list[Path]:
    """Folders that may hold a scene's structure masks, in priority order.

    Looks in every ``segmented/<input folder>_<method>/`` folder. When one method
    has several (the same engine run on different inputs), the one made from
    ``preferred_input`` (a preprocessing folder name, ``_Crop`` or not) comes
    first, then the most recently modified.
    """
    dirs: list[Path] = []
    if not segmented_root.is_dir():
        return dirs
    for method in STRUCTURE_MASK_SUFFIXES:
        candidates = [d for d in segmented_root.glob(f"*_{method}") if d.is_dir()]
        scene_dirs = [d / scene if scene else d for d in candidates]
        scene_dirs = [d for d in scene_dirs if d.is_dir()]
        preferred = {f"{preferred_input}_{method}", f"{preferred_input}_Crop_{method}"} if preferred_input else set()

        def _rank(d: Path, preferred=preferred) -> tuple[bool, float]:
            root = d.parent if scene else d
            return (root.name not in preferred, -d.stat().st_mtime)

        scene_dirs.sort(key=_rank)
        if len(scene_dirs) > 1:
            logger.warning(
                "Several %s structure folders hold scene %s; using %s (ignoring %s). "
                "Set seg_structure_input_source to pick another.",
                method,
                scene,
                scene_dirs[0],
                [str(d) for d in scene_dirs[1:]],
            )
        dirs.extend(scene_dirs)
    return dirs


def _find_compartment_mask(comp_dir: Path, pattern: str, tp: int) -> Path | None:
    """Return the compartment mask for timepoint ``tp``, or ``None``.

    Never falls back to another timepoint's mask: measuring structure overlap
    against the wrong frame silently produces plausible-but-wrong numbers.
    A single mask carrying no ``_T<n>`` token is treated as timepoint-invariant.
    """
    candidates = (
        sorted(comp_dir.glob(pattern)) or sorted(comp_dir.glob("*_cp_masks*.tif")) or sorted(comp_dir.glob("*.tif"))
    )
    for f in candidates:
        ftp = _tp_of(f.name)
        if ftp == tp or (ftp is None and len(candidates) == 1):
            return f
    if candidates:
        logger.warning(
            "No compartment mask for timepoint %d in %s (pattern %r); skipping this timepoint. "
            "Candidates seen: %s. Name the mask with a matching _T%d token, or provide a single "
            "mask with no _T token if it applies to every timepoint.",
            tp,
            comp_dir,
            pattern,
            [f.name for f in candidates],
            tp,
        )
    return None


def _intensity_dir(struct_path: Path, method: str, fallback: Path) -> Path:
    """The folder of the image a structure mask was segmented from.

    A mask in ``segmented/<input>_<method>/[<scene>/]`` came from
    ``preprocessed/<input>/[<scene>/]``, which holds its structure channel. The
    features step's own raw folder need not: it is chosen for the nuclei/cell
    masks, and a label-free one carries only the predicted channels. That folder
    is returned even when it no longer exists, so a missing source reports no
    intensity instead of borrowing another image. Only masks saved next to the
    nuclei/cell masks (older runs) use ``fallback``.
    """
    suffix = f"_{method}"
    engine_dir, scene = struct_path.parent.parent, struct_path.parent.name
    if not (engine_dir.parent.name == "segmented" and engine_dir.name.endswith(suffix)):
        engine_dir, scene = struct_path.parent, ""
    if engine_dir.parent.name == "segmented" and engine_dir.name.endswith(suffix):
        source = engine_dir.parent.parent / "preprocessed" / engine_dir.name[: -len(suffix)]
        return source / scene if scene else source
    return fallback


def _find_raw(raw_dir: Path, ch: int, tp: int) -> Path | None:
    for f in sorted(raw_dir.glob("*.tif")) + sorted(raw_dir.glob("*.tiff")):
        if _ch_of(f.name) == ch and (_tp_of(f.name) == tp or _tp_of(f.name) is None):
            return f
    return None


TRACK_COLUMNS = ("track_id", "lineage_id")
CENTROID_COLUMNS = ("centroid_z_um", "centroid_y_um", "centroid_x_um")
# The tracker and the features step compute the same centroid from the same mask to float precision;
# a different object under a reused label (Nellie numbers every frame from 1) is off by microns.
CENTROID_TOL_UM = 0.05


def _read_tracks(lut_path: Path) -> pd.DataFrame:
    """A lookup table indexed ``(timepoint, object_id)``, with the objects' centroids from ``track_events.csv``."""
    lut = pd.read_csv(lut_path).set_index(["timepoint", "object_id"])
    events = Path(lut_path).parent / "track_events.csv"
    if events.is_file():
        ev = pd.read_csv(events).set_index(["timepoint", "object_id"])
        cents = [c for c in CENTROID_COLUMNS if c in ev.columns]
        lut = lut.join(ev[cents])
    return lut


def _same_objects(measured: pd.DataFrame, tracks: pd.DataFrame) -> bool:
    """Whether ``tracks`` were made from the masks ``measured`` was: every tracked id present, at the same centroid.

    Ids alone prove nothing: Nellie numbers every frame's objects from 1, so masks
    re-segmented after tracking reuse the same ids for different objects.
    """
    if not tracks.index.isin(measured.index).all():
        return False
    cents = [c for c in CENTROID_COLUMNS if c in tracks.columns and c in measured.columns]
    if not cents or tracks.empty:
        return True
    diff = np.abs(measured.loc[tracks.index, cents].to_numpy(float) - tracks[cents].to_numpy(float))
    return bool((diff[~pd.isna(diff)] <= CENTROID_TOL_UM).all())


def _load_track_lut(mask_dir: Path, ch: int) -> pd.DataFrame | None:
    """The structure tracking lookup table for one mask folder and channel, indexed ``(timepoint, object_id)``.

    Carries the objects' centroids too (see :func:`_same_objects`). ``None`` when the
    masks were never tracked (MegaSeg, tracking off) or sit outside ``segmented/``
    (older runs).
    """
    try:
        path = structure_tracked_dir(mask_dir, ch) / "object_id_to_track_id.csv"
    except ValueError:
        return None
    if not path.is_file():
        return None
    try:
        lut = _read_tracks(path)
    except Exception as e:  # noqa: BLE001 - an unreadable LUT loses the track columns, not the features
        logger.warning("Could not read structure tracks %s: %s", path, e)
        return None
    cols = [c for c in (*TRACK_COLUMNS, *CENTROID_COLUMNS) if c in lut.columns]
    return lut[cols] if any(c in lut.columns for c in TRACK_COLUMNS) else None


def relink_structure_tracks(project_root: Path, method: str, channel: int, scene_id: str, lut_path: Path) -> list[Path]:
    """Rewrite one scene's ``track_id`` / ``lineage_id`` in the project's per-object tables of ``method`` / ``channel``.

    Tracking runs after features as often as before, so it relinks the tables the
    features step already wrote (``<project>/features/<features>_structure_<method>_C<ch>.csv``)
    instead of leaving them on the previous tracks. Other scenes' rows are left
    alone. A table whose objects the lookup table does not match was measured on
    other masks: it is left unchanged, with a warning to re-run features.

    Returns the tables rewritten.
    """
    lut = _read_tracks(lut_path)
    cols = [c for c in TRACK_COLUMNS if c in lut.columns]
    suffix = f"_structure_{method}_C{int(channel)}"
    updated: list[Path] = []
    for table in sorted((Path(project_root) / "features").glob(f"*{suffix}.csv")):
        if not is_main_features_table(table.stem[: -len(suffix)]):
            continue
        df = pd.read_csv(win_safe_path(table), dtype={"scene_id": "string"})
        rows = (df["scene_id"] == str(scene_id)).fillna(False).to_numpy()
        if not rows.any():
            continue
        key = pd.MultiIndex.from_frame(df.loc[rows, ["timepoint", "object_id"]])
        in_table = lut.index.get_level_values(0).isin(key.get_level_values(0))
        measured = df.loc[rows].set_index(["timepoint", "object_id"])
        if not _same_objects(measured, lut[in_table]):
            logger.warning(
                "%s was measured on other %s masks than the tracks in %s; re-run features to relink it.",
                table.name,
                method,
                lut_path.parent,
            )
            continue
        for col in cols:
            values = df[col].astype("Int64") if col in df.columns else pd.Series(pd.NA, index=df.index, dtype="Int64")
            values[rows] = lut[col].reindex(key).astype("Int64").to_numpy()
            df[col] = values
        tmp = table.with_name(table.name + ".tmp")
        df.to_csv(win_safe_path(tmp), index=False)
        Path(win_safe_path(tmp)).replace(win_safe_path(table))
        updated.append(table)
        logger.info("Relinked %s rows of %s to %s", int(rows.sum()), table.name, lut_path.parent)
    return updated


@dataclass
class StructureTables:
    """Structure metrics for one scene.

    ``compartments``: one row per compartment object (``scene_id, timepoint,
    object_id, struct_*``), merged into the nuclei/cell table.
    ``objects``: one row per structure instance (``scene_id, timepoint, method,
    channel, structure_id``, shape/intensity, ``parent_<compartment>_id``); split
    per method and channel, with ``structure_id`` as ``object_id``, when written.
    """

    compartments: pd.DataFrame = field(default_factory=pd.DataFrame)
    objects: pd.DataFrame = field(default_factory=pd.DataFrame)


def _owners(inst: np.ndarray, ids: np.ndarray, comp: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Owning compartment id and overlap voxel count for each instance in ``ids``.

    Majority overlap, ties to the lowest compartment id; 0 / 0 when an instance
    touches no compartment object.
    """
    owner = np.zeros(ids.size, dtype=np.int64)
    overlap_vox = np.zeros(ids.size, dtype=np.int64)
    flat_inst = inst.ravel()
    flat_comp = comp.ravel()
    both = (flat_inst > 0) & (flat_comp > 0)
    n_comp = labels.size
    if not (both.any() and n_comp):
        return owner, overlap_vox
    inst_pos = np.searchsorted(ids, flat_inst[both])
    comp_pos = flat_comp[both] - 1  # ``comp`` holds positions 1..n into ``labels``
    # Sparse (instance, compartment) contingency: a dense n_inst x n_comp matrix is
    # 128 MB at 4000 x 4000 while only co-occurring pairs carry information.
    key = inst_pos.astype(np.int64) * n_comp + comp_pos
    uniq, pair_counts = np.unique(key, return_counts=True)
    u_inst = uniq // n_comp
    u_comp = uniq % n_comp
    # Segmented argmax: sort by (instance asc, count desc); lexsort is stable and
    # ``uniq`` ascending, so ties keep the lowest compartment id.
    order = np.lexsort((-pair_counts, u_inst))
    inst_sorted = u_inst[order]
    first = np.concatenate(([0], np.nonzero(np.diff(inst_sorted))[0] + 1))
    owner[inst_sorted[first]] = labels[u_comp[order][first]]
    overlap_vox[inst_sorted[first]] = pair_counts[order][first]
    return owner, overlap_vox


# An eigenvalue below this fraction of an object's largest one is rounding error on a
# flat axis, not real spread (see _object_props).
_FLAT_EIG_REL_TOL = 1e-10


def _object_props(
    inst: np.ndarray,
    raw: np.ndarray | None,
    voxel_xy_um: float | None,
    voxel_z_um: float | None,
) -> pd.DataFrame:
    """Size, shape and intensity of every instance in ``inst`` (index = structure id)."""
    flat = inst.ravel()
    nz = np.flatnonzero(flat)
    if nz.size == 0:
        return pd.DataFrame()
    lab = flat[nz]
    n = int(lab.max()) + 1
    vox_all = np.bincount(lab, minlength=n)
    ids = np.flatnonzero(vox_all)
    vox = vox_all[ids].astype(np.float64)

    coords = np.unravel_index(nz, inst.shape)
    props: dict[str, np.ndarray] = {"volume_voxels": vox_all[ids]}
    for axis, c in zip("zyx", coords, strict=True):
        props[f"centroid_{axis}_px"] = np.bincount(lab, weights=c, minlength=n)[ids] / vox

    boxes = ndi.find_objects(inst)
    ext = np.array([[s.stop - s.start for s in boxes[i - 1]] for i in ids], dtype=np.int64)
    for k, axis in enumerate("zyx"):
        props[f"bbox_{axis}_px"] = ext[:, k]
    props["extent"] = vox / ext.prod(axis=1)

    if voxel_xy_um and voxel_z_um:
        sz, sxy = float(voxel_z_um), float(voxel_xy_um)
        volume = vox * sxy * sxy * sz
        props["volume_um3"] = volume
        for axis, c_px, sp in zip(
            "zyx", ("centroid_z_px", "centroid_y_px", "centroid_x_px"), (sz, sxy, sxy), strict=True
        ):
            props[f"centroid_{axis}_um"] = props[c_px] * sp
        props["equiv_diameter_um"] = np.cbrt(6.0 * volume / np.pi)

        # Surface area = exposed voxel faces x face area. It overestimates a smooth
        # surface (a digitized sphere reads ~1.5x), so sphericity tops out near 0.67.
        padded = np.pad(inst, 1)
        area = np.zeros(n, dtype=np.float64)
        for dim, face_area in ((0, sxy * sxy), (1, sz * sxy), (2, sz * sxy)):
            a = padded[tuple(slice(None, -1) if d == dim else slice(None) for d in range(3))]
            b = padded[tuple(slice(1, None) if d == dim else slice(None) for d in range(3))]
            edge = a != b
            for side in (a[edge], b[edge]):
                side = side[side > 0]
                area += np.bincount(side, minlength=n) * face_area
        surface = area[ids]
        props["surface_area_um2"] = surface
        with np.errstate(divide="ignore", invalid="ignore"):
            props["sphericity"] = np.where(
                surface > 0, (np.pi ** (1 / 3)) * (6.0 * volume) ** (2 / 3) / surface, np.nan
            )

        # Principal axes of the voxel cloud in µm (full length = 4 * sqrt(eigenvalue),
        # the skimage convention). Elongation = major / minor, nan for a flat object.
        # The coordinates are centred on each object's own centroid first. The
        # uncentred form E[xy] - E[x]E[y] cancels catastrophically for an object far
        # from the origin, so a flat axis came out as a tiny positive variance and
        # its elongation as up to ~1e8 instead of nan.
        centroid_px = np.zeros((3, n))
        for k, axis in enumerate("zyx"):
            centroid_px[k, ids] = props[f"centroid_{axis}_px"]
        dev = [(c - centroid_px[k][lab]) * s for k, (c, s) in enumerate(zip(coords, (sz, sxy, sxy), strict=True))]
        cov = np.empty((ids.size, 3, 3))
        for i in range(3):
            for j in range(i, 3):
                m = np.bincount(lab, weights=dev[i] * dev[j], minlength=n)[ids] / vox
                cov[:, i, j] = cov[:, j, i] = m
        eig = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
        # Rounding still leaves a flat axis at ~1e-16 of the largest eigenvalue rather
        # than exactly 0. Treat anything below 1e-10 of it as flat: an axis that would
        # give an elongation above 1e5 is not real spread.
        eig[eig <= _FLAT_EIG_REL_TOL * eig[:, 2:3]] = 0.0
        props["major_axis_um"] = 4.0 * np.sqrt(eig[:, 2])
        props["minor_axis_um"] = 4.0 * np.sqrt(eig[:, 0])
        with np.errstate(divide="ignore", invalid="ignore"):
            props["elongation"] = np.where(eig[:, 0] > 0, np.sqrt(eig[:, 2] / eig[:, 0]), np.nan)

    if raw is not None:
        vals = raw.ravel()[nz].astype(np.float64)
        total = np.bincount(lab, weights=vals, minlength=n)[ids]
        mean_i = total / vox
        sq = np.bincount(lab, weights=vals * vals, minlength=n)[ids] / vox
        props["int_mean"] = mean_i
        props["int_std"] = np.sqrt(np.clip(sq - mean_i * mean_i, 0.0, None))
        props["int_min"] = np.asarray(ndi.minimum(vals, lab, ids), dtype=np.float64)
        props["int_max"] = np.asarray(ndi.maximum(vals, lab, ids), dtype=np.float64)
        props["int_median"] = np.asarray(ndi.median(vals, lab, ids), dtype=np.float64)
        props["int_sum"] = total

    return pd.DataFrame(props, index=pd.Index(ids, name="structure_id"))


def _load_compartment(
    comp_dir: Path, pattern: str
) -> Callable[[int], tuple[np.ndarray, np.ndarray, np.ndarray, int] | None]:
    # One timepoint resident at a time: a scene's full series of int64 volumes is tens
    # of GB (100 x 71x741x701 = ~30 GB). The caller visits timepoints in order.
    cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int] | None] = {}

    def load(tp: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
        if tp not in cache:
            cache.clear()
            cache[tp] = None
            path = _find_compartment_mask(comp_dir, pattern, tp)
            if path is not None:
                try:
                    comp = _load_zyx(path).astype(np.int64)
                except Exception as e:
                    logger.warning("Could not read compartment mask %s: %s", path, e)
                else:
                    # Relabelled to 1..n in ascending label order (0 background, i + 1 for
                    # labels[i]), so every bincount is sized by the object count, not by the
                    # largest track id (ids near 2**40 would otherwise allocate terabytes).
                    fg = comp > 0
                    labels = np.unique(comp[fg])
                    if labels.size:
                        comp_seq = np.zeros(comp.shape, dtype=np.int64)
                        comp_seq[fg] = np.searchsorted(labels, comp[fg]) + 1
                        del comp, fg
                        comp_vox = np.bincount(comp_seq.ravel(), minlength=labels.size + 1)
                        cache[tp] = (comp_seq, labels, comp_vox, int(labels.size))
        return cache[tp]

    return load


def measure_structure_for_scene(
    scene_id: str,
    scene_struct_dir: Path | Sequence[Path],
    compartment_dirs: dict[str, Path],
    compartment_patterns: dict[str, str],
    scene_raw_dir: Path,
    *,
    voxel_xy_um: float | None = None,
    voxel_z_um: float | None = None,
    measure_volume: bool = True,
    measure_intensity: bool = True,
    measure_instances: bool = True,
) -> StructureTables:
    """Compute the per-compartment and per-structure-object tables for one scene.

    ``scene_struct_dir`` is one folder or several in priority order (see
    :func:`discover_structure_masks`). Both tables are empty when the scene has
    no structure masks; ``objects`` is empty when ``measure_instances`` is off.
    """
    masks_by_method = discover_structure_masks(scene_struct_dir)
    if not masks_by_method:
        return StructureTables()

    calibrated = bool(voxel_xy_um and voxel_z_um)
    voxel_um3 = float(voxel_xy_um) ** 2 * float(voxel_z_um) if calibrated else None  # type: ignore[arg-type]
    loaders = {
        label: _load_compartment(d, compartment_patterns.get(label, "*_cp_masks*.tif"))
        for label, d in compartment_dirs.items()
    }

    rows: dict[tuple[int, int], dict[str, float]] = {}
    object_frames: list[pd.DataFrame] = []

    def _row(tp: int, obj_id: int) -> dict[str, float]:
        return rows.setdefault((tp, int(obj_id)), {"timepoint": tp, "object_id": int(obj_id)})

    # Timepoint first, so each compartment mask is loaded once and dropped when the next
    # timepoint starts (see _load_compartment), whatever the number of engines/channels.
    work = sorted(
        ((tp, method, ch, path) for method, by_key in masks_by_method.items() for (ch, tp), path in by_key.items()),
        key=lambda w: w[0],
    )
    no_intensity: set[tuple[str, int]] = set()
    track_luts: dict[tuple[Path, int], pd.DataFrame | None] = {}
    stale_tracks: set[tuple[Path, int]] = set()
    for tp, method, ch, struct_path in work:
        try:
            struct = _load_zyx(struct_path)
        except Exception as e:
            logger.warning("Could not read structure mask %s: %s", struct_path, e)
            continue
        struct_bin = struct > 0
        prefix = f"struct_{method}_C{ch}"

        raw = None
        if measure_intensity:
            intensity_dir = _intensity_dir(struct_path, method, scene_raw_dir)
            rp = _find_raw(intensity_dir, ch, tp)
            if rp is None and (method, ch) not in no_intensity:
                no_intensity.add((method, ch))
                logger.warning(
                    "No C%d image for %s structure masks in %s (e.g. T%d); their intensity metrics are omitted",
                    ch,
                    method,
                    intensity_dir,
                    tp,
                )
            if rp is not None:
                try:
                    raw = _load_zyx(rp).astype(np.float32)
                except Exception as e:
                    logger.warning("Could not read intensity image %s: %s", rp, e)
            if raw is not None and raw.shape != struct_bin.shape:
                logger.warning("Intensity/structure shape mismatch for %s; no intensity metrics", struct_path.name)
                raw = None

        objects = pd.DataFrame()
        if measure_instances:
            if method.startswith("nellie"):  # already instance labels, even when the only label is 1
                inst = struct.astype(np.int64)
            else:
                inst, _ = ndi.label(struct_bin)
            objects = _object_props(inst, raw, voxel_xy_um, voxel_z_um)

        for comp_label, load in loaders.items():
            cached = load(tp)
            if cached is None:
                continue
            comp, labels, comp_vox, n_comp = cached  # comp: positions 1..n into labels
            positions = np.arange(1, n_comp + 1)
            if comp.shape != struct_bin.shape:
                logger.warning(
                    "Structure/%s shape mismatch (%s vs %s) for %s; skipping",
                    comp_label,
                    struct_bin.shape,
                    comp.shape,
                    struct_path.name,
                )
                continue

            # --- semantic: all structure voxels inside each compartment object ---
            struct_per_label = np.bincount(comp[struct_bin].ravel(), minlength=n_comp + 1)
            if measure_volume:
                for pos, lab in zip(positions, labels, strict=True):
                    r = _row(tp, lab)
                    sv = int(struct_per_label[pos])
                    cv = int(comp_vox[pos])
                    r[f"{prefix}_vol_voxels_{comp_label}"] = sv
                    r[f"{prefix}_frac_{comp_label}"] = (sv / cv) if cv else 0.0
                    if voxel_um3:
                        r[f"{prefix}_vol_um3_{comp_label}"] = sv * voxel_um3

            if raw is not None:
                # Only structure voxels matter: reducing over the whole volume made
                # min/max sort ~37M voxels per call (~0.4 s each, 47 of 66 s measured).
                in_struct = struct_bin & (comp > 0)
                vals = raw[in_struct].astype(np.float64)
                labs = comp[in_struct]
                n_vox = np.bincount(labs, minlength=n_comp + 1)[positions]
                total = np.bincount(labs, weights=vals, minlength=n_comp + 1)[positions]
                sq = np.bincount(labs, weights=vals * vals, minlength=n_comp + 1)[positions]
                # Objects with no structure divide by zero here; they are set to 0 below.
                with np.errstate(divide="ignore", invalid="ignore"):
                    mean = total / n_vox
                    stats = {
                        "mean": mean,
                        "std": np.sqrt(np.clip(sq / n_vox - mean * mean, 0.0, None)),
                        "min": ndi.minimum(vals, labs, index=positions) if vals.size else np.zeros(n_comp),
                        "max": ndi.maximum(vals, labs, index=positions) if vals.size else np.zeros(n_comp),
                        "sum": total,
                    }
                for i, lab in enumerate(labels):
                    r = _row(tp, lab)
                    has = struct_per_label[i + 1] > 0
                    for stat, values in stats.items():
                        r[f"{prefix}_int_{stat}_{comp_label}"] = float(values[i]) if has else 0.0

            # --- instances: owner per structure object, then per-owner aggregates ---
            if measure_instances:
                ids = objects.index.to_numpy()
                owner, overlap = _owners(inst, ids, comp, labels)
                if not objects.empty:
                    # The enclosing compartment object: this column is the structure ->
                    # nucleus/cell lookup, like object_id_to_track_id.csv for tracks.
                    objects[f"parent_{comp_label}_id"] = owner
                    objects[f"{comp_label}_overlap_frac"] = overlap / objects["volume_voxels"].to_numpy()
                # {owner id: its objects}. Not groupby.get_group: pandas 3 raises KeyError
                # for a numpy-int key that ``in .groups`` reports present.
                owned = (
                    {int(k): g for k, g in objects[owner > 0].groupby(owner[owner > 0])} if not objects.empty else {}
                )
                for lab in labels:
                    r = _row(tp, lab)
                    grp = owned.get(int(lab))
                    r[f"{prefix}_n_objects_{comp_label}"] = 0 if grp is None else len(grp)
                    if grp is None:
                        continue
                    if calibrated:
                        v = grp["volume_um3"]
                        r[f"{prefix}_obj_vol_mean_um3_{comp_label}"] = float(v.mean())
                        r[f"{prefix}_obj_vol_median_um3_{comp_label}"] = float(v.median())
                        r[f"{prefix}_obj_vol_std_um3_{comp_label}"] = float(v.std(ddof=0))
                        r[f"{prefix}_obj_vol_min_um3_{comp_label}"] = float(v.min())
                        r[f"{prefix}_obj_vol_max_um3_{comp_label}"] = float(v.max())
                        r[f"{prefix}_obj_vol_sum_um3_{comp_label}"] = float(v.sum())
                        r[f"{prefix}_obj_surface_sum_um2_{comp_label}"] = float(grp["surface_area_um2"].sum())
                        r[f"{prefix}_obj_sphericity_mean_{comp_label}"] = float(grp["sphericity"].mean())
                        r[f"{prefix}_obj_elongation_mean_{comp_label}"] = float(grp["elongation"].mean())
                    if "int_mean" in grp:
                        r[f"{prefix}_obj_int_mean_mean_{comp_label}"] = float(grp["int_mean"].mean())

        if not objects.empty:
            key = (struct_path.parent, ch)
            if key not in track_luts:
                track_luts[key] = _load_track_lut(struct_path.parent, ch)
            lut = track_luts[key]
            if lut is not None and key not in stale_tracks:
                tracks = lut.xs(tp, level="timepoint") if tp in lut.index.get_level_values(0) else lut.iloc[:0]
                if _same_objects(objects, tracks):
                    # Specks under the tracking volume floor have no track: left empty.
                    objects = objects.join(tracks[[c for c in TRACK_COLUMNS if c in tracks.columns]].astype("Int64"))
                else:
                    stale_tracks.add(key)
                    logger.warning(
                        "Structure tracks for %s C%d do not match the objects of %s (missing ids or moved "
                        "centroids): the tracking was made from other masks. Re-run tracking; the track columns "
                        "are omitted.",
                        struct_path.parent,
                        ch,
                        struct_path.name,
                    )
            objects = objects.reset_index()
            objects.insert(0, "channel", ch)
            objects.insert(0, "method", method)
            objects.insert(0, "timepoint", tp)
            objects.insert(0, "scene_id", scene_id)
            object_frames.append(objects)

    compartments = pd.DataFrame()
    if rows:
        compartments = pd.DataFrame(list(rows.values()))
        compartments.insert(0, "scene_id", scene_id)
        # Objects with no structure overlap: 0 for counts/volumes/intensities.
        # Shape means stay NaN where a compartment object owns no structure object.
        fill = [c for c in compartments.columns if c.startswith("struct_") and "_obj_" not in c]
        compartments[fill] = compartments[fill].fillna(0.0)
    objects_df = pd.concat(object_frames, ignore_index=True) if object_frames else pd.DataFrame()
    return StructureTables(compartments=compartments, objects=objects_df)


def collect_nellie_feature_tables(scene_dirs: Sequence[Path], scene_id: str) -> dict[str, pd.DataFrame]:
    """Nellie's own feature tables for a scene: {"organelles"|"branches"|"image": frame}.

    Written by segmentation (``seg_nellie_features``) as
    ``<series>_nellie_features_<level>.csv`` in the organelle folder; taken from the
    first of ``scene_dirs`` that has any, with ``scene_id`` prepended.
    """
    for scene_dir in scene_dirs:
        found = {level: sorted(scene_dir.glob(f"*_nellie_features_{level}.csv")) for level in NELLIE_FEATURE_LEVELS}
        if not any(found.values()):
            continue
        tables: dict[str, pd.DataFrame] = {}
        for level, paths in found.items():
            frames = []
            for path in paths:
                df = pd.read_csv(path)
                df.insert(0, "source_table", path.name)
                frames.append(df)
            if frames:
                table = pd.concat(frames, ignore_index=True)
                table.insert(0, "scene_id", scene_id)
                tables[level] = table
        return tables
    return {}
