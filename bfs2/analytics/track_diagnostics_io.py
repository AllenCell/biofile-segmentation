"""Impure glue for the LLM-grade lineage / tracking QC export (plan §5.2 + §5.10).

The pure numeric core lives in :mod:`bfs2.analytics.track_diagnostics`; this
module is its impure counterpart — it reads the project's
``processing_parameters.csv``, (optionally) loads consecutive ``*_tracked.tif``
masks to compute a *true* voxel IoU, reads an optional tracking-phase diagnostics
parquet, and gathers classifier / reproducibility provenance. Keeping all the
file / mask / git / package-metadata access here means the pure core stays
unit-testable on CI without a project tree on disk.

Public surface:

- :func:`load_tracking_config_snapshot` — build a
  :class:`~bfs2.analytics.track_diagnostics.TrackingConfigSnapshot` from a
  project's ``processing_parameters.csv`` (falling back to the
  :class:`bfs2.config.parameter_schema.TrackingParameters` defaults), resolving an
  ``"auto"`` search radius from the project's tracked masks.
- :func:`make_true_iou_fn` — a lazy/cached ``(track_id, t) -> float | None``
  factory that loads ``tracked_t`` and ``tracked_{t-1}`` track-id masks and
  returns the voxel IoU of the track's instance across the pair.
- :func:`load_link_diagnostics_dump` — read ``track_link_diagnostics.parquet``
  (the optional tracking-phase ground-truth dump) into the
  ``{(track_id, t): {...}}`` shape :func:`build_instance_diagnostics` prefers.
- :func:`classifier_provenance` — the primary / extra classifier runs + the
  resolved primary prediction path (the "classifier version" of the export).
- :func:`reproducibility_stamp` — git commit/branch/dirty + a deterministic hash
  of the exact tracking params + the installed ``bfs2`` version.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from bfs2.io.manifest import get_git_info, hash_dict

from .track_diagnostics import TrackingConfigSnapshot

logger = logging.getLogger(__name__)

__all__ = [
    "classifier_provenance",
    "load_link_diagnostics_dump",
    "load_tracking_config_snapshot",
    "make_true_iou_fn",
    "reproducibility_stamp",
]

# CSV ``processing_parameters.csv`` parameter name -> TrackingConfigSnapshot
# field. The CSV keys every tracking param with a ``track_`` prefix, and the
# cost-function IoU weight is ``track_dist_weight_in_cost`` there but
# ``dist_weight`` on the snapshot. ``cost_threshold`` / ``mitosis_cost_threshold``
# / ``daughter_*`` are not exposed in the CSV, so the snapshot's own defaults
# stand in for them. ``z_scale`` is intentionally NOT read: the analytics
# centroids are already in physical µm (isotropic), so the µm-space candidate
# distances need no z anisotropy correction (snapshot default 1.0 is correct).
_CSV_FLOAT_FIELDS: dict[str, str] = {
    "track_dist_weight_in_cost": "dist_weight",
    "track_size_weight": "size_weight",
    "track_motion_weight": "motion_weight",
    "track_min_overlap_fraction": "min_overlap_fraction",
    "track_max_jump_factor": "max_jump_factor",
    "track_max_z_step": "max_z_step",
}

# Fallback search radius (pixels) when masks are unavailable to resolve "auto".
_DEFAULT_SEARCH_RADIUS = 20.0


def _parse_float(raw: Any) -> float | None:
    """Coerce a CSV string/number to a finite float, else ``None``."""
    if raw is None or raw == "":
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value == value and value not in (float("inf"), float("-inf")) else None


def _resolve_auto_radius(project_root: Path, params: Mapping[str, str]) -> float:
    """Estimate the tracking search radius (in µm) from the project's tracked masks.

    Mirrors how the tracker resolves ``search_radius="auto"``: locate the masks
    under ``track_masks_folder`` (relative to ``project_root``) and call
    :func:`bfs2.tracking.file_utils.estimate_search_radius`. That estimate is in
    **pixels**, so we convert it to physical µm by multiplying by ``voxel_xy_um``
    (the reconstruction works in µm); when ``voxel_xy_um`` is absent the pixel
    estimate is returned unscaled. Falls back to :data:`_DEFAULT_SEARCH_RADIUS`
    when masks are absent or estimation fails, so a config snapshot is always
    producible without a tracking re-run.
    """
    folder = params.get("track_masks_folder") or ""
    masks_dir = (project_root / folder) if folder else project_root
    if not masks_dir.exists():  # pragma: no cover - depends on a real project tree
        return _DEFAULT_SEARCH_RADIUS
    try:  # pragma: no cover - needs tifffile + mask files on disk
        from bfs2.tracking.file_utils import estimate_search_radius, find_mask_files

        mask_files = find_mask_files(masks_dir)
        if not mask_files:
            return _DEFAULT_SEARCH_RADIUS
        # Anisotropy ratio = z-spacing / xy-spacing (no dedicated z_scale param).
        vz = _parse_float(params.get("voxel_z_um"))
        vxy = _parse_float(params.get("voxel_xy_um"))
        anisotropy = (vz / vxy) if (vz and vxy and vxy > 0) else None
        radius_px = estimate_search_radius(
            [str(f) for f in mask_files[:3]],
            anisotropy_ratio=anisotropy,
        )
        if not radius_px:
            return _DEFAULT_SEARCH_RADIUS
        # estimate_search_radius returns PIXELS; convert to µm for the µm-space
        # reconstruction (unscaled when no voxel size is known).
        return float(radius_px) * vxy if (vxy and vxy > 0) else float(radius_px)
    except Exception:  # pragma: no cover - estimation best-effort
        return _DEFAULT_SEARCH_RADIUS


def load_tracking_config_snapshot(project_root: str | Path) -> TrackingConfigSnapshot:
    """Build a :class:`TrackingConfigSnapshot` from a project's tracking params.

    Reads ``<project_root>/configs/processing_parameters.csv`` (the same CSV the
    rest of the app persists) via
    :func:`bfs2.config.params_io.load_params_csv`; each known float param
    overrides the corresponding :class:`TrackingConfigSnapshot` default, and an
    absent / blank / non-numeric value keeps the default. The
    ``track_search_radius_um`` param (physical µm, matching the µm centroids the
    reconstruction uses) drives both the radius and ``search_radius_source``: an
    explicit number is taken verbatim (source ``"config"``); a missing/blank/non-
    numeric value (e.g. an ``"auto"`` pixel radius) is resolved from the tracked
    masks via :func:`_resolve_auto_radius` (source ``"auto"``). ``frame_interval_min`` is
    pulled from the same CSV (the analytics interval the Data Viewer uses).
    """
    from bfs2.config.params_io import load_params_csv

    root = Path(project_root)
    params = load_params_csv(root / "configs" / "processing_parameters.csv")

    snapshot = TrackingConfigSnapshot(search_radius=_DEFAULT_SEARCH_RADIUS)

    # The reconstruction works in physical µm (the merged-table centroids are µm),
    # so prefer the µm search radius (``track_search_radius_um``) over the pixel
    # ``track_search_radius`` for an internally-consistent µm-space gate + cost
    # normalization.
    raw_radius = (params.get("track_search_radius_um") or "").strip()
    explicit = _parse_float(raw_radius)
    if explicit is not None and explicit > 0:
        snapshot.search_radius = explicit
        snapshot.search_radius_source = "config"
    else:
        # blank, non-numeric, or "auto" -> resolve from masks (best-effort).
        snapshot.search_radius = _resolve_auto_radius(root, params)
        snapshot.search_radius_source = "auto"

    for csv_field, snap_field in _CSV_FLOAT_FIELDS.items():
        value = _parse_float(params.get(csv_field))
        if value is not None:
            setattr(snapshot, snap_field, value)

    interval = _parse_float(params.get("frame_interval_min"))
    if interval is not None and interval > 0:
        snapshot.frame_interval_min = interval

    return snapshot


def _scene_tracked_dir(project_root: Path, scene: str | None) -> Path | None:
    """Locate the ``tracked/<...>/<scene>/`` dir holding ``*_tracked.tif`` masks.

    The masks must number the tracks the Data Viewer joined, so they come from the
    folder of the run whose LUT the store joins for the scene
    (:func:`bfs2.analytics.track_data.joined_runs_per_scene`), or ``None`` with a
    logged reason when that folder holds none: another run's masks number other
    tracks. With no ``scene``, the one joined run answers; with several, a track id
    names a track in each, so none does.

    A scene no run gave a LUT keeps the older scan of ``tracked/<scene>/`` or
    ``tracked/<tracking_run>/<scene>/`` (3d-flow): the fullest directory whose name
    normalizes to the scene (:func:`~bfs2.analytics.track_data.norm_scene_value`;
    with no scene, the fullest of all), never another scene's. Returns ``None`` when
    none exist.
    """
    tracked = project_root / "tracked"
    if not tracked.exists():
        return None
    from .track_data import joined_runs_per_scene, norm_scene_value

    joined = {
        key: Path(picked.lut.lut).parent
        for key, picked in joined_runs_per_scene(project_root).items()
        if picked.lut is not None and picked.lut.lut
    }
    if not scene and len(joined) > 1:
        logger.warning(
            "No tracked masks without a scene: %d scenes are tracked and a track id names a track in each; "
            "pick a scene. The true IoU falls back to the proxy IoU.",
            len(joined),
        )
        return None
    folder = joined.get(norm_scene_value(scene)) if scene else next(iter(joined.values()), None)
    if folder is not None:
        if next(folder.glob("*_tracked.tif*"), None) is not None:
            return folder
        logger.warning(
            "No tracked masks in %s, the tracking run the Data Viewer joins for scene %s; the true IoU falls back "
            "to the proxy IoU, since another run's masks number other tracks.",
            folder,
            scene,
        )
        return None
    candidates: list[tuple[int, Path]] = []
    seen: set[Path] = set()
    from bfs2.segmentation.structure_segmentation import is_structure_tracked_path

    for tif in tracked.rglob("*_tracked.tif*"):
        d = tif.parent
        if d in seen or is_structure_tracked_path(d):  # organelle tracks are not nuclei tracks
            continue
        seen.add(d)
        if scene and norm_scene_value(d.name) != norm_scene_value(scene):
            continue
        candidates.append((sum(1 for _ in d.glob("*_tracked.tif*")), d))
    if not candidates:
        return None
    return max(candidates, key=lambda c: c[0])[1]


def _scene_token(value: str | None) -> str:
    """Return the ``S<number>`` token of a scene/dir name, else ``""``."""
    if not value:
        return ""
    m = re.search(r"S\d+", str(value))
    return m.group(0) if m else ""


def _tracked_by_timepoint(tracked_dir: Path) -> dict[int, Path]:
    """Map ``timepoint -> *_tracked.tif`` path (by the ``_T<NNN>`` stem token)."""
    out: dict[int, Path] = {}
    for tif in sorted(tracked_dir.glob("*_tracked.tif*")):
        m = re.search(r"_T(\d+)", tif.stem)
        if m:
            out[int(m.group(1))] = tif
    return out


def make_true_iou_fn(
    project_root: str | Path,
    scene: str | None,
    store: Any = None,
) -> Callable[[int, int], float | None]:
    """Build a cached ``(track_id, t) -> voxel IoU | None`` over tracked masks.

    Loads the track-id masks ``tracked_t`` and ``tracked_{t-1}`` for the scene and
    returns the voxel IoU of ``(mask_t == track_id)`` against
    ``(mask_{t-1} == track_id)`` — the true mask overlap of the chosen link, the
    opt-in alternative to the pure proxy IoU. Masks are loaded **lazily** and a
    pair is **cached** so consecutive ``(track_id, t)`` lookups at the same ``t``
    reuse the same two arrays (one timepoint at a time — never the whole
    time-series, per the napari-OOM rule). Returns ``None`` (so the caller falls
    back to the proxy) when the scene has no tracked masks, ``t`` / ``t-1`` is
    missing, or the track is absent in either frame. ``store`` is accepted for
    signature symmetry with the callback but is unused (masks come from disk).
    """
    root = Path(project_root)
    tracked_dir = _scene_tracked_dir(root, scene)
    tp_to_path: dict[int, Path] = _tracked_by_timepoint(tracked_dir) if tracked_dir else {}

    mask_cache: dict[int, Any] = {}
    iou_cache: dict[tuple[int, int], float | None] = {}

    def _load(t: int) -> Any:
        if t not in mask_cache:
            import tifffile

            # Read dtype-preserving: these are track-id masks, and a run with
            # more than 65535 tracks writes them uint32. ``load_single_mask``
            # narrows to uint16, which wraps those ids (65536 -> 0) and made the
            # IoU compare the wrong instances. A missing/unreadable frame stays
            # ``None`` so ``_voxel_iou`` falls back to the proxy IoU.
            try:
                mask_cache[t] = tifffile.imread(str(tp_to_path[t]))
            except Exception as e:
                logger.warning(
                    "Could not read tracked mask %s: %s; the true IoU for timepoint %d falls back "
                    "to the proxy IoU. Re-run tracking for this scene to restore it.",
                    tp_to_path[t],
                    e,
                    t,
                )
                mask_cache[t] = None
            # Bound the cache to the two frames a pair needs (free older frames).
            for stale in [k for k in mask_cache if abs(k - t) > 1]:
                mask_cache.pop(stale, None)
        return mask_cache[t]

    def true_iou(track_id: int, timepoint: int) -> float | None:
        if not tp_to_path:
            return None
        key = (int(track_id), int(timepoint))
        if key in iou_cache:
            return iou_cache[key]
        t = int(timepoint)
        if t not in tp_to_path or (t - 1) not in tp_to_path:
            iou_cache[key] = None
            return None
        result = _voxel_iou(_load(t), _load(t - 1), int(track_id))
        iou_cache[key] = result
        return result

    return true_iou


def _voxel_iou(mask_curr: Any, mask_prev: Any, track_id: int) -> float | None:
    """Voxel IoU of label ``track_id`` between two track-id masks (``xp`` math).

    Returns ``None`` when either mask is missing or the track has no voxels in
    either frame (so the caller falls back to the proxy IoU).
    """
    if mask_curr is None or mask_prev is None:  # pragma: no cover - guarded by caller
        return None
    from bfs2.utils.xp import get_array_module

    xp = get_array_module()
    a = xp.asarray(mask_curr) == track_id
    b = xp.asarray(mask_prev) == track_id
    intersection = float((a & b).sum())
    union = float((a | b).sum())
    if union <= 0:
        return None
    return intersection / union


def load_link_diagnostics_dump(
    project_root: str | Path,
    scene: str | None = None,
) -> dict[tuple[int, int], dict[str, Any]] | None:
    """Read the optional ``track_link_diagnostics.parquet`` dump, if present.

    Returns ``{(track_id, timepoint): {column: value, ...}}`` keyed for the IoU /
    cost preference in
    :func:`bfs2.analytics.track_diagnostics.build_instance_diagnostics`, or
    ``None`` when no dump exists (the reconstruction path then stands alone). The
    dump is searched under ``tracked/`` (scene-token-matched when ``scene`` is
    given) and must carry ``track_id`` + ``timepoint`` columns.
    """
    tracked = Path(project_root) / "tracked"
    if not tracked.exists():
        return None
    files = sorted(tracked.rglob("track_link_diagnostics.parquet"))
    if not files:
        return None
    token = _scene_token(scene)
    if token:
        matched = [f for f in files if token == _scene_token(f.parent.name)]
        if matched:
            files = matched
    try:
        import pandas as pd

        frame = pd.read_parquet(files[0])
    except Exception:  # pragma: no cover - parquet read best-effort
        return None
    if "track_id" not in frame.columns or "timepoint" not in frame.columns:
        return None
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for record in frame.to_dict("records"):
        key = (int(record["track_id"]), int(record["timepoint"]))
        out[key] = dict(record)
    return out


def classifier_provenance(store: Any) -> dict[str, Any]:
    """Return the classifier-run provenance for a Data Viewer ``store`` (§5.10).

    Reads ``store.sources`` (the resolved :class:`~bfs2.analytics.track_data.DataSources`;
    forwarded transparently through the dashboard's ``_StoreProxy``):

    - ``predictions_name`` — the PRIMARY run name (the "classifier version");
      ``None`` when no predictions were merged.
    - ``predictions_path`` — the resolved run directory for that primary run
      (from :func:`bfs2.analytics.track_data.list_prediction_sources`), so the
      exact prediction file is recoverable; ``None`` when unknown.
    - ``extra_predictions`` — the comparison run names
      (``[s.name for s in store.sources.extra_predictions]``).

    Degrades gracefully (all-``None`` / empty) when ``store`` or its ``sources``
    is missing, so a no-predictions export still yields a valid block.
    """
    sources = getattr(store, "sources", None)
    if sources is None:
        return {"predictions_name": None, "predictions_path": None, "extra_predictions": []}

    name = getattr(sources, "predictions_name", None)
    extra = [getattr(s, "name", None) for s in (getattr(sources, "extra_predictions", ()) or ())]
    extra = [e for e in extra if e]

    path: str | None = None
    project_root = getattr(sources, "project_root", "") or ""
    if name and project_root:
        try:
            from .track_data import list_prediction_sources

            path = next((p for n, p in list_prediction_sources(project_root) if n == name), None)
        except Exception:  # pragma: no cover - discovery best-effort
            path = None

    return {"predictions_name": name, "predictions_path": path, "extra_predictions": extra}


def reproducibility_stamp(
    project_root: str | Path,
    config_snapshot: TrackingConfigSnapshot,
) -> dict[str, Any]:
    """Return a git + config-hash + version reproducibility stamp (§5.10).

    - ``git`` — :func:`bfs2.io.manifest.get_git_info` for ``project_root``
      (``{commit, branch, dirty}``; already degrades to ``None``s outside a git
      checkout / in a packaged install).
    - ``config_hash`` — :func:`bfs2.io.manifest.hash_dict` of
      ``asdict(config_snapshot)``, a deterministic hash of the exact tracking
      params used (for staleness / diff detection against a re-run).
    - ``bfs2_version`` — the installed package version
      (``importlib.metadata.version("bfs2")``), or ``None`` when unavailable.

    Lives here (impure) so the report builder in :mod:`bfs2.analytics.lineage_qc`
    stays pure: git / hashes are passed *into* the builder, never computed there.
    """
    git = get_git_info(Path(project_root))
    config_hash = hash_dict(asdict(config_snapshot))

    version: str | None
    try:
        from importlib.metadata import version as _pkg_version

        version = _pkg_version("bfs2")
    except Exception:  # pragma: no cover - packaging / metadata absent
        version = None

    return {"git": git, "config_hash": config_hash, "bfs2_version": version}
