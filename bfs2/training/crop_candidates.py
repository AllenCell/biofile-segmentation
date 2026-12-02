"""Cut, clean and stage 3-D crops for Cellpose fine-tuning.

Three steps, one per ``bfs`` command:

1. :func:`make_crop_candidates` (``bfs make_train_crops``) cuts candidate crops from a
   timelapse's images and label masks and cleans each crop's contact spurs.
2. ``bfs review_train_crops`` opens them in napari
   (:mod:`bfs2.visualization.training_crop_review`) to accept, reject or fix.
3. :func:`stage_accepted_crops` (``bfs stage_train_crops``) copies only the accepted crops
   into a folder ``bfs train`` reads.

A candidate is ``<stem>.tif`` (image), ``<stem>_masks.tif`` (cleaned labels, renumbered
1..n per crop), ``<stem>_masks_removed.tif`` (every voxel the cleaning moved, labelled with
the nucleus it came FROM), optionally ``<stem>_c1.tif`` (a second channel, for review
only), plus ``candidates.csv`` and ``cleaning.csv`` for the folder.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

from bfs2.config.params_io import load_params_csv
from bfs2.training.crop_ops import VoxelSize, clean_contact_spurs, split_labels
from bfs2.training.labelfree_project import find_param_csv
from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)

# Measured on the Liberali organoid (curated ground truth, 48 crops), kept as defaults.
MAX_OBJECTS = 6  # nuclei a split targets; the crop box also holds neighbours, about twice this
MARGIN = (2, 16, 16)  # z, y, x voxels around the chosen nuclei
VOL_LO, VOL_HI = 0.55, 1.6  # x the track's own median volume
MIN_DIVISIONS = 8
WHOLE_FRACTION = 0.98  # a nucleus with at least this much of its volume inside the crop counts as whole
SEED = 20261013

_TIMEPOINT_RE = re.compile(r"_T(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class CropCandidatesResult:
    """What :func:`make_crop_candidates` wrote."""

    output_dir: Path
    n_crops: int
    n_screened: int  # crops cut before the pick
    n_passed_screen: int
    candidates_csv: Path


@dataclass(frozen=True)
class StagedCropsResult:
    """What :func:`stage_accepted_crops` wrote."""

    output_dir: Path
    n_crops: int
    n_nuclei: int
    manifest_csv: Path


def voxel_size_from_project(project_dir: str | Path) -> VoxelSize:
    """``(voxel_z_um, voxel_xy_um, voxel_xy_um)`` from a project's processing_parameters.csv.

    Raises ValueError when either row is blank or unparseable: a guessed voxel size would
    silently mis-scale every physical distance the review tools use.
    """
    csv_path = find_param_csv(Path(project_dir))
    params = load_params_csv(csv_path)
    values = []
    for key in ("voxel_z_um", "voxel_xy_um"):
        raw = str(params.get(key, "")).strip()
        try:
            value = float(raw)
        except ValueError:
            value = 0.0
        if value <= 0:
            raise ValueError(
                f"{csv_path} has no usable {key} (got {raw!r}). Set it in the project, or pass "
                f"--voxel-z-um and --voxel-xy-um explicitly."
            )
        values.append(value)
    return (values[0], values[1], values[1])


def resolve_voxel_size(voxel_z_um: float = 0.0, voxel_xy_um: float = 0.0, project: str | Path = "") -> VoxelSize:
    """Explicit voxel sizes win; otherwise read them from ``project``; otherwise raise.

    Giving only one axis raises: silently falling back for the other would mis-scale the split seed spacing and the
    new-nucleus radius."""
    if (voxel_z_um > 0) != (voxel_xy_um > 0):
        raise ValueError(f"Pass both --voxel-z-um and --voxel-xy-um (got {voxel_z_um} and {voxel_xy_um}), or neither.")
    if voxel_z_um > 0 and voxel_xy_um > 0:
        return (float(voxel_z_um), float(voxel_xy_um), float(voxel_xy_um))
    if project:
        return voxel_size_from_project(project)
    raise ValueError("Voxel size unknown: pass --voxel-z-um and --voxel-xy-um, or --project <project folder>.")


def recorded_voxel_size(candidates_dir: str | Path) -> VoxelSize:
    """The voxel size :func:`make_crop_candidates` recorded in a candidate folder's candidates.csv."""
    csv_path = Path(candidates_dir) / "candidates.csv"
    first = pd.read_csv(csv_path, nrows=1)
    if not {"voxel_z_um", "voxel_xy_um"} <= set(first.columns) or first.empty:
        raise ValueError(f"{csv_path} records no voxel size: pass --voxel-z-um and --voxel-xy-um, or --project.")
    vz, vxy = float(first["voxel_z_um"].iloc[0]), float(first["voxel_xy_um"].iloc[0])
    return (vz, vxy, vxy)


def files_by_timepoint(folder: str | Path, channel: int = -1) -> dict[int, Path]:
    """The TIFFs in ``folder`` keyed by the timepoint in their ``_T<n>`` token.

    ``channel`` >= 0 keeps only names containing ``_C<channel>_`` (BFS writes every channel
    into one folder). Two files on one timepoint is an error, not a guess.
    """
    folder = Path(folder)
    out: dict[int, Path] = {}
    token = f"_C{channel}_".lower()
    for path in sorted(folder.iterdir()):
        name = path.name.lower()
        if not name.endswith((".tif", ".tiff")) or (channel >= 0 and token not in name):
            continue
        match = _TIMEPOINT_RE.search(path.name)
        if match is None:
            continue
        t = int(match.group(1))
        if t in out:
            raise ValueError(
                f"Two files in {folder} for timepoint {t}: {out[t].name} and {path.name}. "
                f"Pass --channel (or --extra-channel) to keep one channel's files."
            )
        out[t] = path
    if not out:
        raise FileNotFoundError(f"No TIFF with a _T<n> timepoint token in {folder} (channel filter {channel}).")
    return out


def cluster_ids(ids: np.ndarray, cents: np.ndarray, limit: int) -> list[np.ndarray]:
    """Split nuclei into spatial groups of at most `limit` by halving along the widest of y and x."""
    if len(ids) <= limit:
        return [ids]
    axis = int(np.argmax(np.ptp(cents[:, 1:], axis=0))) + 1  # split in y or x only
    order = np.argsort(cents[:, axis])
    half = len(ids) // 2
    return cluster_ids(ids[order[:half]], cents[order[:half]], limit) + cluster_ids(
        ids[order[half:]], cents[order[half:]], limit
    )


def read_lineage(lineage_csv: str | Path) -> tuple[dict[int, int], dict[int, int]]:
    """``(birth frame of each daughter track, last frame of each mother track)`` from a lineage table.

    Needs ``track_id`` and ``parent_id`` and either ``first``/``last`` per track or a
    ``timepoint`` per detection (the tracker's per-object table).
    """
    df = pd.read_csv(lineage_csv)
    missing = {"track_id", "parent_id"} - set(df.columns)
    if missing:
        raise ValueError(f"{lineage_csv} lacks column(s) {sorted(missing)}; it needs track_id and parent_id.")
    if {"first", "last"} <= set(df.columns):
        spans = df.groupby("track_id").agg(first=("first", "min"), last=("last", "max"))
    elif "timepoint" in df.columns:
        spans = df.groupby("track_id").agg(first=("timepoint", "min"), last=("timepoint", "max"))
    else:
        raise ValueError(f"{lineage_csv} needs first/last columns or a timepoint column.")
    parents = df.dropna(subset=["parent_id"]).drop_duplicates("track_id")
    births = {int(k): int(spans.loc[k, "first"]) for k in parents["track_id"]}
    mothers_end = {
        int(p): int(spans.loc[int(p), "last"]) for p in parents["parent_id"].astype(float) if int(p) in spans.index
    }
    return births, mothers_end


def _crop_box(mask: np.ndarray, ids: np.ndarray, margin: tuple[int, int, int]) -> tuple[slice, slice, slice]:
    sl = ndi.find_objects(np.isin(mask, ids).astype(np.uint8))[0]
    z, y, x = (
        slice(max(0, s.start - mg), min(dim, s.stop + mg)) for s, mg, dim in zip(sl, margin, mask.shape, strict=True)
    )
    return (z, y, x)


def make_crop_candidates(
    image_dir: str | Path,
    mask_dir: str | Path,
    output_dir: str | Path,
    voxel_size: VoxelSize,
    *,
    t_first: int | None = None,
    t_last: int | None = None,
    n: int = 48,
    tracked: bool | None = None,
    lineage_csv: str | Path | None = None,
    channel: int = -1,
    extra_channel_dir: str | Path | None = None,
    extra_channel: int = -1,
    whole_frame_until: int = -1,
    max_objects: int = MAX_OBJECTS,
    margin: tuple[int, int, int] = MARGIN,
    vol_lo: float = VOL_LO,
    vol_hi: float = VOL_HI,
    min_divisions: int = MIN_DIVISIONS,
    prefix: str = "crop",
    seed: int = SEED,
    clean: bool = True,
) -> CropCandidatesResult:
    """Cut up to ``n`` candidate crops from frames ``t_first..t_last`` (inclusive; default all).

    Frames up to ``whole_frame_until`` are one crop of every object; later frames are split
    into spatial groups of at most ``max_objects`` nuclei, boxed with ``margin`` voxels.

    With ``tracked`` masks (labels consistent across frames; default: every mask filename
    contains ``_tracked``), a crop is skipped when any whole nucleus in it is outside
    ``vol_lo..vol_hi`` x its own track's median volume over the frame range (likely a merge
    or a fragment) -- unless it is a dividing mother or new daughter per ``lineage_csv``.
    Untracked masks skip that screen. The pick takes ``min_divisions`` division crops first
    (needs ``lineage_csv``), then spreads the rest evenly over time.

    ``clean`` runs :func:`~bfs2.training.crop_ops.clean_contact_spurs` on every crop.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    images = files_by_timepoint(image_dir, channel)
    masks = files_by_timepoint(mask_dir)
    extras: dict[int, Path] = {}
    if extra_channel >= 0 or extra_channel_dir:
        extras = files_by_timepoint(extra_channel_dir or image_dir, extra_channel)
    frames = sorted(
        t for t in set(images) & set(masks) if (t_first is None or t >= t_first) and (t_last is None or t <= t_last)
    )
    if not frames:
        raise ValueError(
            f"No timepoint in {t_first}..{t_last} has both an image in {image_dir} and a mask in {mask_dir}."
        )
    if tracked is None:
        tracked = all("_tracked" in masks[t].name for t in frames)
    births, mothers_end = read_lineage(lineage_csv) if lineage_csv else ({}, {})
    voxel_um3 = float(np.prod(voxel_size))
    logger.info(
        f"Cutting crops from {len(frames)} frames T{frames[0]}-T{frames[-1]} "
        f"({'tracked: per-track volume screen on' if tracked else 'untracked: volume screen off'})"
    )

    def special(k: int, t: int) -> bool:  # a new daughter or a mother in its last frames
        return births.get(k) in (t, t - 1) or (k in mothers_end and 0 <= mothers_end[k] - t <= 1)

    # pass 1: per-frame volumes and every candidate box, without keeping the masks in memory
    vols: dict[int, dict[int, float]] = {}
    found: list[dict[str, Any]] = []
    for t in frames:
        cm = tifffile.imread(masks[t])
        ids_all, counts = np.unique(cm[cm > 0], return_counts=True)
        vols[t] = {int(i): float(c) * voxel_um3 for i, c in zip(ids_all, counts, strict=True)}
        ids = np.array(sorted(vols[t]))
        if not len(ids):
            continue
        cents = np.array(ndi.center_of_mass(np.ones_like(cm), cm, ids))
        groups = [ids] if t <= whole_frame_until else cluster_ids(ids, cents, max_objects)
        for g in groups:
            box = _crop_box(cm, g, margin)
            crop = cm[box]
            inside, inside_counts = np.unique(crop[crop > 0], return_counts=True)
            whole = [
                c * voxel_um3 >= WHOLE_FRACTION * vols[t][int(k)] for k, c in zip(inside, inside_counts, strict=True)
            ]
            found.append(
                {
                    "t": t,
                    "box": box,
                    "inside": [int(k) for k in inside],
                    "whole": whole,
                    "n_division_objects": sum(special(int(k), t) for k in inside),
                    "whole_frame": len(groups) == 1,
                }
            )
    if not found:
        raise ValueError(f"No labelled objects in {mask_dir} over T{frames[0]}-T{frames[-1]}.")
    median: dict[int, float] = {}
    if tracked:
        for k in {k for v in vols.values() for k in v}:
            median[k] = float(np.median([v[k] for v in vols.values() if k in v]))
    for c in found:
        c["odd"] = [
            k
            for k, whole in zip(c["inside"], c["whole"], strict=True)
            if tracked and whole and not special(k, c["t"]) and not vol_lo <= vols[c["t"]][k] / median[k] <= vol_hi
        ]
    df = pd.DataFrame(found)
    passed = df[df.odd.map(len) == 0].copy()
    logger.info(f"{len(df)} crops over T{frames[0]}-T{frames[-1]}; {len(passed)} pass the volume screen")

    # pick: divisions first, then spread the rest evenly over time
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    div = passed[passed.n_division_objects > 0]
    picked += list(div.iloc[np.linspace(0, len(div) - 1, min(min_divisions, len(div))).round().astype(int)].index)
    rest = passed.drop(index=picked)
    bins = np.array_split(rest.sort_values("t").index.to_numpy(), max(1, n - len(picked)))
    picked += [int(rng.choice(b)) for b in bins if len(b)]
    sel = df.loc[sorted(set(picked), key=lambda i: (df.t[i], i))].head(n)

    rows, per_object = [], []
    for i, r in enumerate(sel.itertuples(), start=1):
        t, box = int(r.t), r.box
        stem = f"{prefix}_T{t:04d}_z{box[0].start}_y{box[1].start}_x{box[2].start}"
        m = tifffile.imread(masks[t])[box]
        # renumber through the crop's own labels: a lookup sized by the largest id would
        # allocate gigabytes for a uint32 mask whose ids run near 2**32
        ids, inverse = np.unique(m, return_inverse=True)
        crop_mask = (np.arange(len(ids), dtype=np.uint16) + (ids[0] != 0))[inverse].reshape(m.shape)
        ids = ids[ids > 0]
        tifffile.imwrite(output_dir / f"{stem}.tif", tifffile.imread(images[t])[box], compression="zstd")
        if t in extras:
            tifffile.imwrite(output_dir / f"{stem}_c1.tif", tifffile.imread(extras[t])[box], compression="zstd")
        if clean:
            cleaned, removed = clean_contact_spurs(crop_mask)
        else:
            cleaned, removed = crop_mask, np.zeros_like(crop_mask)
        tifffile.imwrite(output_dir / f"{stem}_masks.tif", cleaned, compression="zstd")
        tifffile.imwrite(output_dir / f"{stem}_masks_removed.tif", removed, compression="zstd")
        new_ids, before = np.unique(crop_mask[crop_mask > 0], return_counts=True)
        lost = dict(zip(*np.unique(removed[removed > 0], return_counts=True), strict=True))
        per_object += [
            {"stem": stem, "label": int(k), "voxels": int(c), "spur_voxels": int(lost.get(k, 0))}
            for k, c in zip(new_ids, before, strict=True)
        ]
        rows.append(
            {
                "candidate": i,
                "stem": stem,
                "t": t,
                "z0": box[0].start,
                "z1": box[0].stop,
                "y0": box[1].start,
                "y1": box[1].stop,
                "x0": box[2].start,
                "x1": box[2].stop,
                "n_objects": len(ids),
                "n_division_objects": int(r.n_division_objects),
                "whole_frame": bool(r.whole_frame),
                "source_labels": " ".join(str(int(k)) for k in ids),
                "spur_voxels_removed": int((removed > 0).sum()),
                "nuclei_with_spurs": len(lost),
                "split_labels": " ".join(map(str, split_labels(cleaned))),
                "voxel_z_um": voxel_size[0],
                "voxel_xy_um": voxel_size[1],
            }
        )
    candidates_csv = output_dir / "candidates.csv"
    pd.DataFrame(rows).to_csv(candidates_csv, index=False)
    pd.DataFrame(per_object, columns=["stem", "label", "voxels", "spur_voxels"]).to_csv(
        output_dir / "cleaning.csv", index=False
    )
    logger.info(f"Wrote {len(rows)} candidates to {output_dir}")
    return CropCandidatesResult(output_dir, len(rows), len(df), len(passed), candidates_csv)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_accepted_crops(candidates_dir: str | Path, output_dir: str | Path) -> StagedCropsResult:
    """Copy the crops whose LAST verdict in review.csv is "accept" into ``output_dir`` for ``bfs train``.

    Each gets ``<stem>.tif`` and ``<stem>_masks.tif`` -- the reviewer's ``<stem>_masks_edited.tif``
    when it exists, else the cleaned mask. Rejected, unsure and unreviewed crops are left out.
    ``manifest.csv`` records stem, frame, nuclei, mask source and the sha256 of both files, so a
    training run traces back to the exact masks it learned from. ``output_dir`` must be new or
    empty, so an earlier training set is never overwritten.
    """
    src, out = Path(candidates_dir), Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"{out} is not empty: stage into a new folder so earlier training sets stay as they were."
        )
    review_csv = src / "review.csv"
    if not review_csv.exists():
        raise FileNotFoundError(f"No review.csv in {src}: review the crops first (bfs review_train_crops {src}).")
    cands = pd.read_csv(src / "candidates.csv", keep_default_na=False).set_index("stem")
    review = pd.read_csv(review_csv, keep_default_na=False).drop_duplicates("stem", keep="last")
    accepted = review[review.verdict == "accept"]
    if accepted.empty:
        raise ValueError(f"No crop in {review_csv} has 'accept' as its last verdict; nothing to stage.")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in accepted.itertuples():
        stem = str(r.stem)
        edited = src / f"{stem}_masks_edited.tif"
        mask_src = edited if edited.exists() else src / f"{stem}_masks.tif"
        shutil.copy2(src / f"{stem}.tif", out / f"{stem}.tif")
        shutil.copy2(mask_src, out / f"{stem}_masks.tif")
        m = tifffile.imread(out / f"{stem}_masks.tif")
        rows.append(
            {
                "stem": stem,
                "t": int(cands.loc[stem, "t"]),
                "nuclei": int(len(np.unique(m[m > 0]))),
                "mask_source": "edited" if edited.exists() else "cleaned",
                "image_sha256": _sha256(out / f"{stem}.tif"),
                "mask_sha256": _sha256(out / f"{stem}_masks.tif"),
            }
        )
    manifest = pd.DataFrame(rows).sort_values("t")
    manifest_csv = out / "manifest.csv"
    manifest.to_csv(manifest_csv, index=False)
    logger.info(
        f"{len(manifest)} accepted crops staged in {out}: frames T{manifest.t.min()}-T{manifest.t.max()}, "
        f"{manifest.nuclei.sum()} nuclei"
    )
    return StagedCropsResult(out, len(manifest), int(manifest.nuclei.sum()), manifest_csv)
