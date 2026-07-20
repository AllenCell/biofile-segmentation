"""Optional tracking-phase diagnostics dump (plan §5.3).

This is the **ground-truth** companion to the post-hoc reconstruction in
:mod:`bfs2.analytics.track_diagnostics`. When the (default-off) config flag
``track_dump_diagnostics`` is enabled, :class:`NucleusTracker._track_overlap`
hands the *actual* cost matrix it solved — plus the chosen assignment — to a
:class:`DiagnosticsCollector`, which records, per linked current nucleus:

- ``timepoint``, ``track_id`` (the assigned id), ``curr_object_id``,
- ``chosen_prev_object_id`` (the previous-frame label it linked to),
- ``iou`` (recovered from the chosen pair's cost-matrix entry — the exact value
  the Hungarian solver minimized), ``distance`` (anisotropy-corrected centroid
  distance), the four cost terms + ``total_cost``,
- the top-K ``(object_id, cost)`` runner-up candidates from the cost column,
- ``search_radius``, ``gate_pass``, and a ``decision_path`` tag.

The rows are written to ``track_link_diagnostics.parquet`` in the scene's
tracked-output directory, keyed (``track_id``, ``timepoint``) so
:func:`bfs2.analytics.track_diagnostics_io.load_link_diagnostics_dump` can feed
:func:`bfs2.analytics.track_diagnostics.build_instance_diagnostics`, which
*prefers* this verbatim dump over the proxy reconstruction.

**No behavior change when the flag is off**: the tracker never constructs a
collector, so this module is inert. The numeric tracking path is untouched —
the collector only *reads* the already-built cost matrix and the already-decided
assignment; it never feeds back into linking.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "DiagnosticsCollector",
    "recover_iou_from_cost",
]

# How many runner-up candidates (besides the chosen link) to record per current
# nucleus. Small + bounded so the parquet stays compact even on dense frames.
_TOP_K_CANDIDATES = 3


def recover_iou_from_cost(
    total_cost: float,
    distance: float,
    search_radius: float,
    dist_weight: float,
    size_term: float | None = None,
    motion_term: float | None = None,
) -> float:
    """Invert the overlap cost-matrix formula to recover the IoU of a link.

    ``build_overlap_cost_matrix`` computes the full cost as::

        cost = distance / search_radius + dist_weight * (1 - IoU)
               + size_weight * |Δarea| / max(area)        # the ``size_term``
               + motion_weight * ||cand - pred||_aniso / R  # the ``motion_term``

    The solver minimizes that *full* cost, so the IoU can only be recovered after
    the non-distance/IoU contributions are removed. ``size_term`` and
    ``motion_term`` (each already weighted, ``None`` when not applicable) are
    subtracted before inverting::

        IoU = 1 - (cost - distance/R - size_term - motion_term) / dist_weight

    Clamped to ``[0, 1]``. With ``dist_weight <= 0`` the IoU term carries no
    signal, so ``0.0`` is returned (the conservative "no recoverable overlap").
    """
    if dist_weight <= 0:
        return 0.0
    radius = max(float(search_radius), 1e-6)
    residual = float(total_cost) - float(distance) / radius
    if size_term is not None:
        residual -= float(size_term)
    if motion_term is not None:
        residual -= float(motion_term)
    iou = 1.0 - residual / float(dist_weight)
    return max(0.0, min(1.0, iou))


@dataclass
class DiagnosticsCollector:
    """Accumulates per-link tracking diagnostics rows for the optional parquet dump.

    One collector is created per scene/position (only when
    ``track_dump_diagnostics`` is on) and fed once per frame transition via
    :meth:`record_frame`. The collector is **passive**: it inspects the cost
    matrix the tracker already built and the assignment it already made, deriving
    distance / recovered-IoU / cost-term breakdowns for the chosen link and the
    nearest runner-up candidates. It performs no GPU work and never influences
    linking, so the tracker behaves identically whether or not it is present.
    """

    search_radius: float
    dist_weight: float
    size_weight: float = 0.0
    motion_weight: float = 0.0
    z_scale: float = 1.0
    cost_threshold: float = 1.0
    dummy_cost: float = 2.0
    top_k: int = _TOP_K_CANDIDATES
    rows: list[dict[str, Any]] = field(default_factory=list)

    def record_frame(
        self,
        curr_timepoint: int,
        prev_nuclei: list,
        curr_nuclei: list,
        cost_matrix: np.ndarray | None,
        row_to_curr: dict[int, int] | dict[int, list[int]],
    ) -> None:
        """Record one row per matched current nucleus for this frame transition.

        ``row_to_curr`` maps a previous-nucleus row index to the current-nucleus
        column index/indices it was linked to (the assignment the tracker
        committed). BOTH shapes are accepted: the one-to-one GPU/CPU assignment
        paths pass a single index per prev (``dict[int, int]``), while the
        post-commit collection pass passes a *list* (``dict[int, list[int]]``) so
        a mitosis (one parent linking to two daughters) records *both* daughter
        links instead of overwriting one. ``cost_matrix`` is the dense
        ``(n_prev, n_curr)`` matrix the solver used; when it is ``None`` (e.g.
        the GPU fast path returned no matrix) only the track-id / object-id
        linkage is recorded and the numeric fields are left ``None``.
        """
        for prev_idx, curr in row_to_curr.items():
            # Normalize both caller shapes: a single int (one-to-one GPU/CPU
            # assignment) or a list (the mitosis-aware collection pass).
            curr_indices = curr if isinstance(curr, (list, tuple)) else (curr,)
            for curr_idx in curr_indices:
                self._record_link(prev_idx, curr_idx, curr_timepoint, prev_nuclei, curr_nuclei, cost_matrix)

    def _record_link(
        self,
        prev_idx: int,
        curr_idx: int,
        curr_timepoint: int,
        prev_nuclei: list,
        curr_nuclei: list,
        cost_matrix: np.ndarray | None,
    ) -> None:
        """Append the diagnostics row for a single committed ``prev -> curr`` link."""
        if not (0 <= prev_idx < len(prev_nuclei)) or not (0 <= curr_idx < len(curr_nuclei)):
            return
        prev_n = prev_nuclei[prev_idx]
        curr_n = curr_nuclei[curr_idx]
        track_id = getattr(curr_n, "track_id", None)
        if track_id is None:
            # Not a committed link (e.g. unlinked after a swap); skip — the
            # post-hoc path covers it.
            return

        distance = _aniso_distance(
            getattr(prev_n, "centroid", None),
            getattr(curr_n, "centroid", None),
            self.z_scale,
        )

        # Size/motion contributions are needed *before* recovering IoU: the
        # solver minimized the full cost (incl. these), so they must be removed
        # before inverting the distance+IoU portion (motion is unreconstructable
        # here -> None, treated as a measured-zero contribution by the recovery).
        size_term = self._size_term(prev_n, curr_n)
        motion_term: float | None = None

        cost = None
        iou = None
        candidates: list[tuple[int | None, float]] = []
        if cost_matrix is not None and prev_idx < cost_matrix.shape[0] and curr_idx < cost_matrix.shape[1]:
            cost = float(cost_matrix[prev_idx, curr_idx])
            if distance is not None:
                iou = recover_iou_from_cost(
                    cost, distance, self.search_radius, self.dist_weight, size_term, motion_term
                )
            candidates = self._runner_up_candidates(cost_matrix, prev_nuclei, prev_idx, curr_idx)

        terms = self._cost_terms(distance, iou, size_term, motion_term)

        self.rows.append(
            {
                "timepoint": int(curr_timepoint),
                "track_id": int(track_id),
                "curr_object_id": _label(curr_n),
                "chosen_prev_object_id": _label(prev_n),
                "chosen_prev_track_id": _track(prev_n),
                "iou": iou,
                "distance": distance,
                "distance_term": terms["distance_term"],
                "iou_term": terms["iou_term"],
                "size_term": terms["size_term"],
                "motion_term": terms["motion_term"],
                "total_cost": cost,
                "search_radius": float(self.search_radius),
                "gate_pass": cost is not None and cost < self.cost_threshold,
                "decision_path": _decision_path(curr_n, prev_n),
                "candidate_object_ids": [c[0] for c in candidates],
                "candidate_costs": [c[1] for c in candidates],
                "n_candidates": len(candidates),
            }
        )

    def _runner_up_candidates(
        self,
        cost_matrix: np.ndarray,
        prev_nuclei: list,
        chosen_prev_idx: int,
        curr_idx: int,
    ) -> list[tuple[int | None, float]]:
        """Top-K alternative ``(prev_object_id, cost)`` for one current nucleus.

        Scans the cost column for ``curr_idx``, excludes the chosen row and any
        dummy-cost (no-overlap / out-of-range) entries, and returns the cheapest
        ``top_k`` runner-ups sorted ascending. These are the links the solver
        *could* have made — a small Δcost flags an ambiguous decision.
        """
        col = np.asarray(cost_matrix[:, curr_idx], dtype=float)
        order = np.argsort(col)
        out: list[tuple[int | None, float]] = []
        for r in order:
            r = int(r)
            if r == chosen_prev_idx:
                continue
            c = float(col[r])
            if c >= self.dummy_cost - 1e-6:
                continue
            if r < len(prev_nuclei):
                out.append((_label(prev_nuclei[r]), c))
            if len(out) >= self.top_k:
                break
        return out

    def _size_term(self, prev_n: Any, curr_n: Any) -> float | None:
        """Weighted area-similarity term ``size_weight * |Δarea| / max(area)``.

        ``None`` when the run carries no size weight or either area is missing —
        the same condition under which the cost matrix omitted the term, so the
        IoU recovery subtracts nothing.
        """
        if self.size_weight <= 0:
            return None
        a_prev = _area(prev_n)
        a_curr = _area(curr_n)
        if a_prev is None or a_curr is None:
            return None
        denom = max(a_prev, a_curr)
        return float(self.size_weight) * (abs(a_prev - a_curr) / denom) if denom > 0 else 0.0

    def _cost_terms(
        self,
        distance: float | None,
        iou: float | None,
        size_term: float | None,
        motion_term: float | None,
    ) -> dict[str, float | None]:
        """Per-term breakdown matching the cost-matrix formula (for the dump row).

        ``size_term`` / ``motion_term`` are the already-weighted contributions
        computed by the caller (the same values subtracted when recovering IoU);
        the motion term is ``None`` because it is not reconstructable here.
        """
        radius = max(float(self.search_radius), 1e-6)
        distance_term = (float(distance) / radius) if distance is not None else None
        iou_term = (float(self.dist_weight) * (1.0 - float(iou))) if iou is not None else None
        return {
            "distance_term": distance_term,
            "iou_term": iou_term,
            "size_term": size_term,
            "motion_term": motion_term,
        }

    def to_dataframe(self):
        """Return the accumulated rows as a pandas DataFrame (empty when none)."""
        import pandas as pd

        if not self.rows:
            return pd.DataFrame(
                columns=[
                    "timepoint",
                    "track_id",
                    "curr_object_id",
                    "chosen_prev_object_id",
                    "chosen_prev_track_id",
                    "iou",
                    "distance",
                    "distance_term",
                    "iou_term",
                    "size_term",
                    "motion_term",
                    "total_cost",
                    "search_radius",
                    "gate_pass",
                    "decision_path",
                    "candidate_object_ids",
                    "candidate_costs",
                    "n_candidates",
                ]
            )
        return pd.DataFrame(self.rows)

    def write(self, output_dir: str | Path, filename: str = "track_link_diagnostics.parquet") -> Path | None:
        """Write the accumulated rows to ``output_dir/filename`` as parquet.

        Returns the written path, or ``None`` when there are no rows or the write
        fails (best-effort: a diagnostics dump must never break a tracking run).
        List-valued candidate columns are serialized to JSON strings so any
        parquet engine round-trips them.
        """
        if not self.rows:
            return None
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / filename
        try:
            import json

            frame = self.to_dataframe().copy()
            for col in ("candidate_object_ids", "candidate_costs"):
                if col in frame.columns:
                    frame[col] = frame[col].apply(lambda v: json.dumps(list(v)) if v is not None else "[]")
            frame.to_parquet(path, index=False)
        except Exception as exc:  # noqa: BLE001 - dump is best-effort, never fatal
            logger.warning(f"Failed to write tracking diagnostics dump to {path}: {type(exc).__name__}: {exc}")
            return None
        logger.info(f"Wrote tracking diagnostics dump: {path} ({len(self.rows)} links)")
        return path


# --------------------------------------------------------------------------- #
# Internal helpers (pure)                                                     #
# --------------------------------------------------------------------------- #
def _aniso_distance(
    cent_prev: Any,
    cent_curr: Any,
    z_scale: float,
) -> float | None:
    """Anisotropy-corrected (z*z_scale) Euclidean distance between two centroids.

    Centroids are ``(z, y, x)`` in voxels (the tracker's convention); the z
    component is scaled by ``z_scale`` so the distance matches the metric
    ``build_overlap_cost_matrix`` uses. ``None`` when either centroid is missing.
    """
    if cent_prev is None or cent_curr is None:
        return None
    a = np.asarray(cent_prev, dtype=float)
    b = np.asarray(cent_curr, dtype=float)
    if a.shape != b.shape or a.size < 1:
        return None
    diff = a - b
    if diff.size >= 1:
        diff = diff.copy()
        diff[0] *= float(z_scale)  # anisotropy correction on z (first axis)
    return float(np.sqrt(np.sum(diff * diff)))


def _label(nucleus: Any) -> int | None:
    val = getattr(nucleus, "label_id", None)
    return int(val) if val is not None else None


def _track(nucleus: Any) -> int | None:
    val = getattr(nucleus, "track_id", None)
    return int(val) if val is not None else None


def _area(nucleus: Any) -> float | None:
    val = getattr(nucleus, "area", None)
    return float(val) if val is not None else None


def _decision_path(curr_n: Any, prev_n: Any) -> str:
    """Tag how the link came to be, from the nuclei's parent linkage.

    - ``mitosis`` — the current nucleus carries a ``parent_id`` (set only by the
      swap-if-better / volume mitosis paths when a track divides),
    - ``matched`` — a normal continuation link (current inherits prev's track id),
    - ``new`` — no parent linkage recorded (a fresh track).
    """
    if getattr(curr_n, "parent_id", None) is not None:
        return "mitosis"
    if getattr(curr_n, "parent_object_number", None) is not None:
        return "matched"
    return "new"
