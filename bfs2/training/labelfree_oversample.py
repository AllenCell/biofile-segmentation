"""
Phenotype (mitotic) oversampling for the GPU-resident tiled label-free trainer.

Mirrors the cellpose fine-tune's class-oversampling (``bfs2/training/sampling.py``):
rare phenotypes (mitosis, apoptosis, ...) are under-represented in brightfield ->
fluorescence training crops, so this module biases the per-epoch tile order toward tiles
that contain a non-interphase object. The bias is expressed as a target *fraction of
crops per epoch* and/or flexible cellpose-style ``class_fraction_rules``.

The logic here is pure (numpy / Counter / a passed-in ``np.random.Generator``) so it is
unit-testable without a GPU. The trainer (WI-4) loads each stack's gold mask, builds the
``{label: predicted_class}`` map (``class_filter.load_label_class_map``), then calls:

  ``object_centroids`` -> ``tile_class_counts`` -> ``is_oversample_tile`` -> ``build_oversampled_order``

to set the per-epoch tile order.

Precedence: an explicit ``class_fraction_rules`` entry wins for its own class, while the
convenience ``oversample_fraction`` covers *all* non-interphase objects. A tile is an
"oversample tile" if EITHER signal fires (see :func:`is_oversample_tile`).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from bfs2.training.class_filter import ClassRule, count_classes
from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)


def resolve_predictions_csv(project_dir: Path, explicit: Path | None) -> Path | None:
    """Resolve the classifier predictions CSV for a training project.

    Returns ``explicit`` when it exists, else the newest (by mtime)
    ``classifier_predictions/*/predictions.csv`` under ``project_dir``, else ``None``.
    """
    if explicit is not None:
        explicit = Path(explicit)
        if explicit.exists():
            return explicit
        logger.warning("Explicit predictions CSV %s does not exist; falling back to autodiscovery.", explicit)

    pred_root = Path(project_dir) / "classifier_predictions"
    if not pred_root.is_dir():
        return None
    candidates = sorted(
        pred_root.glob("*/predictions.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def boundary_weight_volume(mask: np.ndarray, alpha: float = 3.0, sigma: float = 2.0) -> np.ndarray:
    """Per-voxel boundary-emphasis weight from an instance ``mask``.

    ``weight = 1 + alpha * gaussian_blur(boundary, sigma)`` where ``boundary`` marks every voxel
    whose label differs from a neighbour along any axis (object rims AND inter-object contacts).
    The result is ~``1 + alpha`` on nucleus boundaries and decays to ``1.0`` in flat interiors and
    background. Used as the per-voxel weight in the ``l1_boundary`` loss so the model spends
    capacity on the rims (where L1 regression-to-median smears the edge) rather than uniformly.

    A Gaussian blur of the boundary is a fast, separable approximation of the exact
    ``exp(-distance_to_boundary / sigma)`` falloff (the exact EDT is prohibitively slow on
    full-resolution gold masks). Pure / testable; works for any positive integer 3D labelling.
    """
    from scipy import ndimage

    arr = np.asarray(mask)
    b = np.zeros(arr.shape, dtype=np.float32)
    for ax in range(arr.ndim):
        diff = np.asarray(np.diff(arr, axis=ax) != 0, dtype=np.float32)
        lo = [slice(None)] * arr.ndim
        hi = [slice(None)] * arr.ndim
        lo[ax] = slice(0, -1)
        hi[ax] = slice(1, None)
        np.maximum(b[tuple(lo)], diff, out=b[tuple(lo)])
        np.maximum(b[tuple(hi)], diff, out=b[tuple(hi)])
    if not b.any():
        return np.ones(arr.shape, dtype=np.float32)
    blurred = ndimage.gaussian_filter(b, sigma=float(sigma))
    return (1.0 + float(alpha) * blurred).astype(np.float32)


def object_centroids(mask: np.ndarray) -> dict[int, tuple[float, float, float]]:
    """Return the 3D ``(z, y, x)`` centroid of every nonzero label in ``mask``.

    Memory-light, vectorized via per-z-plane :func:`numpy.bincount`: the voxel count and the
    per-axis coordinate sums are accumulated one z-plane at a time, so peak working memory is a
    single plane (``Y*X``) rather than the whole volume. The result is identical to summing each
    coordinate per label divided by the voxel count per label.

    The previous implementation materialized three full-volume ``np.indices`` coordinate grids
    (int64), which on a full-resolution gold mask (e.g. 202x2048x2048 = 847M voxels) cost ~20 GB
    and ~45 s per stack -- the dominant idle before training. This keeps the same centroids for a
    few hundred MB and a few seconds. Pure / testable; requires a 3D ``(Z, Y, X)`` labelling.
    """
    arr = np.asarray(mask)
    if arr.size == 0:
        return {}

    n_labels = int(arr.max())
    if n_labels <= 0:
        return {}

    n_z, n_y, n_x = arr.shape  # 3D required (mirrors the old np.indices unpack)
    minlength = n_labels + 1
    counts = np.zeros(minlength, dtype=np.float64)
    sum_z = np.zeros(minlength, dtype=np.float64)
    sum_y = np.zeros(minlength, dtype=np.float64)
    sum_x = np.zeros(minlength, dtype=np.float64)

    # Per-plane coordinate weights (computed once, reused for every z-plane).
    y_w = np.broadcast_to(np.arange(n_y, dtype=np.float64)[:, None], (n_y, n_x)).reshape(-1)
    x_w = np.broadcast_to(np.arange(n_x, dtype=np.float64)[None, :], (n_y, n_x)).reshape(-1)

    for z in range(n_z):
        flat = np.ascontiguousarray(arr[z]).reshape(-1)
        plane_counts = np.bincount(flat, minlength=minlength).astype(np.float64)
        counts += plane_counts
        sum_z += float(z) * plane_counts
        sum_y += np.bincount(flat, weights=y_w, minlength=minlength)
        sum_x += np.bincount(flat, weights=x_w, minlength=minlength)

    out: dict[int, tuple[float, float, float]] = {}
    for label in range(1, minlength):
        n = counts[label]
        if n <= 0:
            continue
        out[label] = (
            float(sum_z[label] / n),
            float(sum_y[label] / n),
            float(sum_x[label] / n),
        )
    return out


def tile_class_counts(
    centroids: dict[int, tuple[float, float, float]],
    label_class_map: dict[int, str],
    start: tuple[int, int, int],
    roi: tuple[int, int, int],
) -> Counter:
    """Count phenotype classes whose object CENTROID falls in the tile ``[start, start+roi)``.

    An object is assigned to exactly one tile region for counting (the one whose half-open
    ``(z, y, x)`` box contains its centroid). ``label_class_map`` maps object label ->
    lower-cased class name (see ``class_filter.load_label_class_map``).
    """
    z0, y0, x0 = start
    dz, dy, dx = roi
    z1, y1, x1 = z0 + dz, y0 + dy, x0 + dx

    inside: list[int] = []
    for label, (cz, cy, cx) in centroids.items():
        if z0 <= cz < z1 and y0 <= cy < y1 and x0 <= cx < x1:
            inside.append(label)
    return count_classes(inside, label_class_map)


def is_oversample_tile(
    counts: Counter,
    interphase_class: str,
    rules: list[tuple[ClassRule, float]],
) -> bool:
    """True if the tile should be oversampled.

    Fires when EITHER:
      * the tile has >= 1 non-interphase object (``interphase_class`` excluded,
        case-insensitive), OR
      * any class rule in ``rules`` is satisfied by ``counts``.

    The convenience non-interphase signal covers *all* rare phenotypes; explicit ``rules``
    let a caller target a specific class regardless of the interphase baseline.
    """
    interphase = interphase_class.lower()
    for cls, n in counts.items():
        if n > 0 and cls.lower() != interphase:
            return True
    return any(rule.is_satisfied(counts) for rule, _frac in rules)


def build_oversampled_order(
    tile_flags: list[bool],
    target_fraction: float,
    rng: np.random.Generator,
) -> list[int]:
    """Per-epoch tile-index order whose expected oversample-tile fraction == ``target_fraction``.

    ``tile_flags[i]`` marks tile ``i`` as an oversample tile. The order is built by
    DUPLICATING oversample tiles so that, in expectation, a draw of length ``len(tile_flags)``
    from the returned order is ``target_fraction`` oversample tiles. The order is shuffled
    deterministically with the passed ``rng``.

    Falls back to a plain shuffled order (every tile once) when there are no oversample
    tiles, or when ``target_fraction <= 0`` (caller logs the no-op).
    """
    n = len(tile_flags)
    base = list(range(n))
    if n == 0:
        return base

    over = [i for i, flag in enumerate(tile_flags) if flag]
    common = [i for i, flag in enumerate(tile_flags) if not flag]

    if not over or target_fraction <= 0.0:
        rng.shuffle(base)
        return base
    if not common or target_fraction >= 1.0:
        # Everything is (or should be treated as) an oversample tile.
        rng.shuffle(base)
        return base

    # Keep every common tile once; duplicate oversample tiles to hit the target fraction.
    # Solve over_count / (over_count + len(common)) == target_fraction for over_count.
    n_common = len(common)
    over_count = int(round(target_fraction * n_common / (1.0 - target_fraction)))
    over_count = max(len(over), over_count)  # never fewer than one pass of the oversample tiles

    order: list[int] = list(common)
    # Repeat the oversample pool enough times, then trim to over_count.
    reps = -(-over_count // len(over))  # ceil division
    pool = (over * reps)[:over_count]
    order.extend(pool)

    rng.shuffle(order)
    return order
