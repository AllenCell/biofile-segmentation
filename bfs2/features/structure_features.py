"""Per-compartment structure-mask metrics for BFS2 feature extraction.

Structure masks (``*_megaseg_masks.tif`` / ``*_nellie_masks.tif``) are
co-located with the nuclei/cell masks in each scene folder and keyed by the
real FL channel they were segmented from. For every compartment (nucleus,
cell) and every structure channel this computes, per object:

* **volume** — structure voxels inside the compartment object (voxels, µm³,
  and fraction-of-compartment);
* **intensity** — stats of the structure's own FL channel within the
  ``structure ∩ compartment`` region (mean/std/min/max);
* **instances** — number of 3D connected-component structure objects assigned
  to the compartment object (by centroid) plus per-object volume stats.

Output columns follow ``struct_<method>_C<ch>_<metric>_<compartment>`` so the
classifier can consume them like any other per-object feature.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

logger = logging.getLogger(__name__)

_CH_RE = re.compile(r"(?<![A-Za-z])C(\d+)")
_TP_RE = re.compile(r"_T(\d+)")
_STRUCT_SUFFIXES = {"megaseg": "_megaseg_masks", "nellie": "_nellie_masks"}


def _tp_of(name: str) -> int | None:
    m = _TP_RE.search(name)
    return int(m.group(1)) if m else None


def _ch_of(name: str) -> int | None:
    m = _CH_RE.search(name)
    return int(m.group(1)) if m else None


def _load_zyx(path: Path) -> np.ndarray:
    arr = np.asarray(tifffile.imread(str(path)))
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def discover_structure_masks(scene_dir: Path) -> dict[str, dict[tuple[int, int], Path]]:
    """Map method -> {(channel, timepoint): mask_path} for a scene folder."""
    found: dict[str, dict[tuple[int, int], Path]] = {}
    if not scene_dir.exists():
        return found
    for method, suffix in _STRUCT_SUFFIXES.items():
        for f in sorted(scene_dir.glob(f"*{suffix}.tif")) + sorted(scene_dir.glob(f"*{suffix}.tiff")):
            ch = _ch_of(f.name)
            tp = _tp_of(f.name)
            if ch is None:
                continue
            found.setdefault(method, {})[(ch, tp if tp is not None else 0)] = f
    return found


def _find_compartment_mask(comp_dir: Path, pattern: str, tp: int) -> Path | None:
    candidates = (
        sorted(comp_dir.glob(pattern)) or sorted(comp_dir.glob("*_cp_masks*.tif")) or sorted(comp_dir.glob("*.tif"))
    )
    for f in candidates:
        ftp = _tp_of(f.name)
        if ftp == tp or (ftp is None and len(candidates) == 1):
            return f
    return candidates[0] if candidates else None


def _find_raw(raw_dir: Path, ch: int, tp: int) -> Path | None:
    for f in sorted(raw_dir.glob("*.tif")) + sorted(raw_dir.glob("*.tiff")):
        if _ch_of(f.name) == ch and (_tp_of(f.name) == tp or _tp_of(f.name) is None):
            return f
    return None


def measure_structure_for_scene(
    scene_id: str,
    scene_struct_dir: Path,
    compartment_dirs: dict[str, Path],
    compartment_patterns: dict[str, str],
    scene_raw_dir: Path,
    *,
    voxel_xy_um: float | None = None,
    voxel_z_um: float | None = None,
    measure_volume: bool = True,
    measure_intensity: bool = True,
    measure_instances: bool = True,
) -> pd.DataFrame:
    """Compute structure metrics for one scene; returns a wide per-object frame.

    Columns: ``scene_id, timepoint, object_id`` + ``struct_*`` measurements.
    Empty frame when no structure masks are present.
    """
    masks_by_method = discover_structure_masks(scene_struct_dir)
    if not masks_by_method:
        return pd.DataFrame()

    voxel_um3 = None
    if voxel_xy_um and voxel_z_um:
        voxel_um3 = float(voxel_xy_um) * float(voxel_xy_um) * float(voxel_z_um)

    try:
        from scipy import ndimage as ndi
    except Exception:  # pragma: no cover - scipy is a hard dep in practice
        ndi = None

    rows: dict[tuple[int, int], dict[str, float]] = {}

    # Cache loaded compartment masks (+ derived per-label voxel counts) keyed by
    # (comp_label, tp). The compartment mask depends only on (comp_label, tp), so
    # it is otherwise re-read and re-bincounted once per (method, channel).
    comp_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray, int] | None] = {}

    def _row(tp: int, obj_id: int) -> dict[str, float]:
        return rows.setdefault((tp, int(obj_id)), {"timepoint": tp, "object_id": int(obj_id)})

    for method, by_key in masks_by_method.items():
        for (ch, tp), struct_path in by_key.items():
            try:
                struct = _load_zyx(struct_path)
            except Exception as e:
                logger.warning("Could not read structure mask %s: %s", struct_path, e)
                continue
            struct_bin = struct > 0

            raw = None
            if measure_intensity:
                rp = _find_raw(scene_raw_dir, ch, tp)
                if rp is not None:
                    try:
                        raw = _load_zyx(rp).astype(np.float32)
                    except Exception:
                        raw = None

            struct_inst = None
            if measure_instances:
                if struct.max() > 1:  # already labelled (Nellie)
                    struct_inst = struct.astype(np.int64)
                elif ndi is not None:
                    struct_inst, _ = ndi.label(struct_bin)

            for comp_label, comp_dir in compartment_dirs.items():
                cache_key = (comp_label, tp)
                if cache_key in comp_cache:
                    cached = comp_cache[cache_key]
                else:
                    pattern = compartment_patterns.get(comp_label, "*_cp_masks*.tif")
                    cmp_path = _find_compartment_mask(comp_dir, pattern, tp)
                    if cmp_path is None:
                        comp_cache[cache_key] = None
                        cached = None
                    else:
                        try:
                            comp = _load_zyx(cmp_path).astype(np.int64)
                        except Exception:
                            comp_cache[cache_key] = None
                            cached = None
                        else:
                            labels = np.unique(comp)
                            labels = labels[labels > 0]
                            if labels.size == 0:
                                comp_cache[cache_key] = None
                                cached = None
                            else:
                                lmax = int(comp.max())
                                comp_vox = np.bincount(comp.ravel(), minlength=lmax + 1)
                                cached = (comp, labels, comp_vox, lmax)
                                comp_cache[cache_key] = cached

                if cached is None:
                    continue
                comp, labels, comp_vox, lmax = cached

                if comp.shape != struct_bin.shape:
                    logger.warning(
                        "Structure/%s shape mismatch (%s vs %s) for %s; skipping",
                        comp_label,
                        struct_bin.shape,
                        comp.shape,
                        struct_path.name,
                    )
                    continue
                sel = struct_bin
                struct_per_label = np.bincount(comp[sel].ravel(), minlength=lmax + 1)

                prefix = f"struct_{method}_C{ch}"
                for lab in labels:
                    r = _row(tp, lab)
                    sv = int(struct_per_label[lab])
                    cv = int(comp_vox[lab])
                    if measure_volume:
                        r[f"{prefix}_vol_voxels_{comp_label}"] = sv
                        r[f"{prefix}_frac_{comp_label}"] = (sv / cv) if cv else 0.0
                        if voxel_um3:
                            r[f"{prefix}_vol_um3_{comp_label}"] = sv * voxel_um3

                if measure_intensity and raw is not None and raw.shape == comp.shape:
                    comp_struct = np.where(sel, comp, 0)
                    if ndi is not None:
                        means = ndi.mean(raw, comp_struct, index=labels)
                        stds = ndi.standard_deviation(raw, comp_struct, index=labels)
                        mins = ndi.minimum(raw, comp_struct, index=labels)
                        maxs = ndi.maximum(raw, comp_struct, index=labels)
                        for i, lab in enumerate(labels):
                            r = _row(tp, lab)
                            has = struct_per_label[lab] > 0
                            r[f"{prefix}_int_mean_{comp_label}"] = float(means[i]) if has else 0.0
                            r[f"{prefix}_int_std_{comp_label}"] = float(stds[i]) if has else 0.0
                            r[f"{prefix}_int_min_{comp_label}"] = float(mins[i]) if has else 0.0
                            r[f"{prefix}_int_max_{comp_label}"] = float(maxs[i]) if has else 0.0

                if measure_instances and struct_inst is not None:
                    inst_ids = np.unique(struct_inst)
                    inst_ids = inst_ids[inst_ids > 0]
                    counts: dict[int, int] = {}
                    vols: dict[int, list[int]] = {}
                    if inst_ids.size:
                        # F28: assign each structure instance to the compartment
                        # object it overlaps *most* (majority/overlap-based), not
                        # the single voxel under its centroid. A centroid can fall
                        # in background or a neighbouring object for concave or
                        # straddling instances, silently mis-assigning the whole
                        # instance. We tally instance-vs-compartment voxel overlap
                        # and take the dominant compartment per instance.
                        # Per-instance voxel counts via bincount (avoids allocating
                        # a full int64 volume just to sum ones).
                        inst_vox = np.bincount(struct_inst.ravel())
                        flat_inst = struct_inst.ravel()
                        flat_comp = comp.ravel()
                        overlap = (flat_inst > 0) & (flat_comp > 0)
                        n_inst = inst_ids.size
                        n_comp = labels.size
                        if overlap.any() and n_comp:
                            inst_pos = np.searchsorted(inst_ids, flat_inst[overlap])
                            comp_pos = np.searchsorted(labels, flat_comp[overlap])
                            # contingency[instance, compartment] = overlap voxels
                            contingency = np.zeros((n_inst, n_comp), dtype=np.int64)
                            np.add.at(contingency, (inst_pos, comp_pos), 1)
                            best_comp = contingency.argmax(axis=1)
                            best_overlap = contingency[np.arange(n_inst), best_comp]
                            for k in range(n_inst):
                                if best_overlap[k] > 0:
                                    owner = int(labels[best_comp[k]])
                                    counts[owner] = counts.get(owner, 0) + 1
                                    vols.setdefault(owner, []).append(int(inst_vox[inst_ids[k]]))
                    for lab in labels:
                        r = _row(tp, lab)
                        n = counts.get(int(lab), 0)
                        r[f"{prefix}_n_objects_{comp_label}"] = n
                        if n and voxel_um3:
                            v = np.asarray(vols[int(lab)], dtype=np.float64) * voxel_um3
                            r[f"{prefix}_obj_vol_mean_um3_{comp_label}"] = float(v.mean())
                            r[f"{prefix}_obj_vol_median_um3_{comp_label}"] = float(np.median(v))

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(list(rows.values()))
    df.insert(0, "scene_id", scene_id)
    # Fill missing struct columns with 0 (objects with no structure overlap).
    struct_cols = [c for c in df.columns if c.startswith("struct_")]
    df[struct_cols] = df[struct_cols].fillna(0.0)
    return df
