"""Hand BFS outputs to luxar, and check that a luxar fit kept every nucleus.

luxar (https://github.com/royerlab/luxar) turns a volume into Gaussian splats
for browser viewing. It runs in its own environment (it needs its own torch
stack), so BFS never imports it: BFS writes the tracks luxar reads
(:func:`bfs2.tracking.geff_export.write_geff` with ``frame_timepoints``, via
``bfs luxar-tracks``) and scores the volumes luxar renders (``bfs luxar-qc``).

luxar's failure mode on nuclei is to reproduce a dim nucleus Its failure mode on nuclei is to reproduce a dim nucleus
too faintly or drop it, and a fitted store gives no per-object signal of that.
BFS already has the answer key: the nucleus masks. For each label this module
compares the mean intensity of luxar's render (``luxar gsplat render``) with the
source volume the fit was made from, and flags labels whose signal fell below
``min_retention``.

A luxar fit reconstructs ``V - image_min`` and never adds ``image_min`` back
(luxar ``gsplats/fit_basis.py``): the background floor it subtracted is gone
from the render. The source is therefore compared on the same basis,
``clip(V - image_min, 0)``. Skipping that shift scores every nucleus against a
different quantity than the fit reproduced. A nucleus that sits entirely at or
below the floor has no signal left on that basis at all; it is flagged as
``below_floor`` because the floor itself erased it.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from bfs2.tracking.file_utils import extract_timepoint_from_filename

logger = logging.getLogger(__name__)

# Planes per accumulation pass. Bounds the float64 temporaries to a slab rather
# than the whole volume (a lattice timepoint is ~690 M voxels).
_SLAB_PLANES = 32


def read_luxar_image_min(store_path: str | Path) -> float | None:
    """Return the level a luxar fit subtracted, or None when the store does not record it.

    Mirrors luxar's ``fit_image_min``: ``image_min`` is what normalization
    actually subtracted, and ``floor`` is only a fallback (a ``batch-fit merge``
    store records ``floor`` alone). Both live on the store's ``pipeline`` group.
    A missing, non-finite or negative value is treated as not recorded.
    """
    import zarr

    # luxar consolidates its splat arrays, which use luxar's own codecs (luxar_delta_v1);
    # zarr cannot parse those here, so read only the pipeline group's own metadata.
    root = zarr.open_group(str(store_path), mode="r", use_consolidated=False)
    try:
        attrs = dict(root["pipeline"].attrs)
    except KeyError:
        return None
    for key in ("image_min", "floor"):
        value = attrs.get(key)
        if not isinstance(value, int | float):
            continue
        level = float(value)
        if math.isfinite(level) and level >= 0:
            return level
    return None


def nucleus_signal_retention(
    source: np.ndarray,
    rendered: np.ndarray,
    labels: np.ndarray,
    *,
    image_min: float | None = None,
    min_retention: float = 0.8,
) -> pd.DataFrame:
    """Per-label signal kept by a luxar render, relative to its source volume.

    Parameters
    ----------
    source : ndarray
        The volume the fit was made from (raw or denoised), in its own units.
    rendered : ndarray
        ``luxar gsplat render`` output on the same voxel grid as ``source``.
    labels : ndarray
        Integer nucleus mask on the same grid; 0 is background.
    image_min : float or None
        The level the fit subtracted (:func:`read_luxar_image_min`). None means
        no shift, which is only right for a fit made with ``--floor none`` on
        data whose minimum is 0.
    min_retention : float
        Labels whose ``retention`` is below this are flagged.

    Returns
    -------
    pandas.DataFrame
        One row per label with ``label``, ``n_voxels``, ``source_mean`` (on the
        fit basis), ``rendered_mean``, ``retention`` (rendered / source mean;
        NaN when the source mean is 0), ``below_floor`` and ``flagged``.
    """
    _check_grids(source.shape, rendered.shape, labels.shape, labels.dtype)

    def slabs() -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        for z in range(0, labels.shape[0], _SLAB_PLANES):
            window = slice(z, z + _SLAB_PLANES)
            yield source[window], rendered[window], labels[window]

    return _retention_from_slabs(slabs(), image_min=image_min, min_retention=min_retention)


def _check_grids(
    source_shape: tuple[int, ...],
    rendered_shape: tuple[int, ...],
    labels_shape: tuple[int, ...],
    labels_dtype: np.dtype,
) -> None:
    if not (source_shape == rendered_shape == labels_shape):
        raise ValueError(
            f"source {source_shape}, rendered {rendered_shape} and labels {labels_shape} must share one voxel grid. "
            "A fit made in physical space renders on a different grid: re-render it with "
            f"`luxar gsplat render <store> <out> --shape {','.join(str(s) for s in source_shape)}`, "
            "or fit in voxel space (the luxar default)."
        )
    if np.dtype(labels_dtype).kind not in "iu":
        raise ValueError(f"labels must be an integer mask, got dtype {labels_dtype}")


def _retention_from_slabs(
    slabs: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]], *, image_min: float | None, min_retention: float
) -> pd.DataFrame:
    """Accumulate per-label sums over ``(source, rendered, labels)`` z-slabs and build the table."""
    counts = np.zeros(1, dtype=np.int64)
    source_sum = np.zeros(1, dtype=np.float64)
    rendered_sum = np.zeros(1, dtype=np.float64)
    shift = float(image_min) if image_min else 0.0

    for src_slab, ren_slab, lab_slab in slabs:
        lab = np.asarray(lab_slab).ravel()
        n_bins = int(lab.max()) + 1 if lab.size else 1
        if n_bins > counts.size:
            grow = n_bins - counts.size
            counts = np.pad(counts, (0, grow))
            source_sum = np.pad(source_sum, (0, grow))
            rendered_sum = np.pad(rendered_sum, (0, grow))
        src = np.asarray(src_slab, dtype=np.float64).ravel()
        if shift:
            src = np.clip(src - shift, 0.0, None)
        counts += np.bincount(lab, minlength=counts.size)
        source_sum += np.bincount(lab, weights=src, minlength=counts.size)
        rendered_sum += np.bincount(lab, weights=np.asarray(ren_slab, dtype=np.float64).ravel(), minlength=counts.size)

    ids = np.flatnonzero(counts)
    ids = ids[ids != 0]
    n = counts[ids]
    source_mean = source_sum[ids] / n
    rendered_mean = rendered_sum[ids] / n
    below_floor = source_mean <= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        retention = np.where(below_floor, np.nan, rendered_mean / source_mean)

    table = pd.DataFrame(
        {
            "label": ids.astype(np.int64),
            "n_voxels": n,
            "source_mean": source_mean,
            "rendered_mean": rendered_mean,
            "retention": retention,
            "below_floor": below_floor,
            "flagged": below_floor | (retention < min_retention),
        }
    )
    logger.info(
        f"luxar retention: {int(table['flagged'].sum())}/{len(table)} labels flagged "
        f"(min_retention={min_retention}, image_min={image_min}, {int(below_floor.sum())} below the floor)"
    )
    return table


def _tiff_slabs(path: Path) -> Iterator[np.ndarray]:
    """Yield a 3-D TIFF in z-slabs of ``_SLAB_PLANES`` pages, so a whole volume is never resident.

    Falls back to reading the whole series when it is not stored one page per
    z-plane (a tiled or single-page 3-D layout), which is correct but not bounded.
    """
    import tifffile

    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        pages = series.pages
        if len(series.shape) == 3 and len(pages) == series.shape[0]:
            for z in range(0, series.shape[0], _SLAB_PLANES):
                yield np.stack([page.asarray() for page in pages[z : z + _SLAB_PLANES]])
            return
        volume = series.asarray()
    for z in range(0, volume.shape[0], _SLAB_PLANES):
        yield volume[z : z + _SLAB_PLANES]


def tiff_signal_retention(
    source_path: str | Path,
    rendered_path: str | Path,
    labels_path: str | Path,
    *,
    image_min: float | None = None,
    min_retention: float = 0.8,
) -> pd.DataFrame:
    """:func:`nucleus_signal_retention` read straight from three TIFFs, one slab at a time.

    A lattice timepoint is ~690 M voxels, so loading source, render and mask whole
    costs 7-8 GB before any work; this holds only ``_SLAB_PLANES`` planes of each.
    Shapes and the mask dtype are checked from the headers before any pixel is read.
    """
    import tifffile

    def header(path: str | Path) -> tuple[tuple[int, ...], np.dtype]:
        with tifffile.TiffFile(path) as tif:
            return tuple(tif.series[0].shape), tif.series[0].dtype

    (src_shape, _), (ren_shape, _), (lab_shape, lab_dtype) = (
        header(p) for p in (source_path, rendered_path, labels_path)
    )
    _check_grids(src_shape, ren_shape, lab_shape, lab_dtype)
    slabs = zip(
        _tiff_slabs(Path(source_path)), _tiff_slabs(Path(rendered_path)), _tiff_slabs(Path(labels_path)), strict=True
    )
    return _retention_from_slabs(slabs, image_min=image_min, min_retention=min_retention)


def parse_timepoint_list(spec: str | int | Sequence[int | str]) -> list[int] | None:
    """Parse ``"100-199"``, ``"0,5,10"`` or a mix into sorted timepoints; ``""`` means all (None).

    Fire hands ``--timepoints 0,5,10`` over as the tuple ``(0, 5, 10)`` and
    ``--timepoints 7`` as an int; only specs holding a range stay strings.
    """
    if isinstance(spec, list | tuple):
        spec = ",".join(str(part) for part in spec)
    spec = str(spec).strip()
    if not spec:
        return None
    timepoints: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        try:
            if sep:
                first, last = int(lo), int(hi)
                if last < first:
                    raise ValueError
                timepoints.update(range(first, last + 1))
            else:
                timepoints.add(int(part))
        except ValueError:
            raise ValueError(
                f"timepoints={spec!r}: {part!r} is not a timepoint or an ascending range. "
                "Use comma-separated values and ranges, e.g. '100-199' or '0,5,10-20'."
            ) from None
    return sorted(timepoints)


def index_by_timepoint(folder: str | Path, patterns: tuple[str, ...]) -> dict[int, Path]:
    """Map each timepoint to the one path in ``folder`` whose name carries it (``_T0100`` etc.)."""
    found: dict[int, Path] = {}
    for pattern in patterns:
        for path in sorted(Path(folder).glob(pattern)):
            tp = extract_timepoint_from_filename(path.name)
            if tp is None:
                continue
            if tp in found and found[tp] != path:
                raise ValueError(
                    f"{folder}: timepoint {tp} matches both {found[tp].name} and {path.name}. "
                    "Point at a folder holding one file per timepoint."
                )
            found[tp] = path
    return found


def run_luxar_qc(
    source_dir: str | Path,
    rendered_dir: str | Path,
    masks_dir: str | Path,
    *,
    gsplats_dir: str | Path | None = None,
    image_min: float | None = None,
    min_retention: float = 0.8,
) -> pd.DataFrame:
    """Score every timepoint present in all three folders; see :func:`nucleus_signal_retention`.

    Files are matched by the timepoint in their names. ``image_min`` is read per
    timepoint from the matching ``*.gsplats.zarr`` in ``gsplats_dir``; an explicit
    ``image_min`` overrides it for every timepoint. Returns one table with a
    ``timepoint`` column and ``image_min`` as applied.
    """
    tiffs = ("*.tif", "*.tiff")
    sources = index_by_timepoint(source_dir, tiffs)
    renders = index_by_timepoint(rendered_dir, tiffs)
    masks = index_by_timepoint(masks_dir, tiffs)
    stores = index_by_timepoint(gsplats_dir, ("*.gsplats.zarr",)) if gsplats_dir else {}

    common = sorted(set(sources) & set(renders) & set(masks))
    if not common:
        raise FileNotFoundError(
            f"No timepoint has a source TIFF in {source_dir}, a render in {rendered_dir} and a mask in "
            f"{masks_dir} (found {len(sources)}, {len(renders)} and {len(masks)} timepoints). "
            "File names must carry the timepoint, e.g. _T0100."
        )
    skipped = sorted((set(sources) | set(renders) | set(masks)) - set(common))
    if skipped:
        logger.warning(
            f"luxar QC: {len(skipped)} timepoint(s) lack a source, render or mask and are skipped: {skipped}"
        )

    if image_min is None and not gsplats_dir:
        logger.warning(
            "luxar QC: no gsplats_dir or image_min given, so sources are compared unshifted. A luxar fit "
            "subtracts its background floor and never adds it back, so retention reads low unless the fit "
            "used --floor none on data whose minimum is 0."
        )
    tables = []
    for tp in common:
        level = image_min
        if level is None and gsplats_dir:
            if tp not in stores:
                raise FileNotFoundError(
                    f"No *.gsplats.zarr for timepoint {tp} in {gsplats_dir}, so the level the fit subtracted is "
                    "unknown. Pass image_min explicitly, or point gsplats_dir at the fitted stores."
                )
            level = read_luxar_image_min(stores[tp])
            if level is None:
                logger.warning(
                    f"luxar QC: {stores[tp].name} records no image_min or floor, so timepoint {tp} is scored "
                    "unshifted and its retention reads low if the fit subtracted a floor. Pass image_min "
                    "explicitly if you know the level."
                )
        table = tiff_signal_retention(sources[tp], renders[tp], masks[tp], image_min=level, min_retention=min_retention)
        table.insert(0, "timepoint", tp)
        table["image_min"] = level
        tables.append(table)
    return pd.concat(tables, ignore_index=True)
