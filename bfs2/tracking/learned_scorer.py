"""Learned scoring of the ambiguous decisions the hand-written tracking gates admit.

The gates in ``mitosis_detection`` and ``cost_functions.swap_if_better`` decide a division from
one cue at a time. What they still let through -- a mother that simply continued while a
neighbour's cell appeared beside her -- no single cue separates from a real division, but several
together can. This module turns a candidate the gates ADMITTED into a fixed feature vector built
only from what the tracker holds at decision time (geometry, sizes, signal, border contact, track
history, appearance, the assignment's own link costs, local density and flow) and scores it with
a small gradient-boosted tree ensemble. Nothing here names a dataset or a modality.

The model can only VETO: a candidate it scores below its threshold is refused like any other
gate refusal, so where the rules are unambiguous -- no candidate, or a candidate the model
accepts -- behaviour is unchanged, and with no model loaded it is identical.

The ensemble is stored as JSON (``export_hist_gradient_boosting``) and evaluated here with numpy,
so loading it needs no scikit-learn and no pickle. ``scripts/train_tracking_scorer.py`` builds it.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Sequence
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial import cKDTree

from bfs2.tracking.cost_functions import SparseCost, as_float64
from bfs2.tracking.plausibility_gates import equivalent_radius

if TYPE_CHECKING:
    from .nucleus_tracker import Nucleus

logger = logging.getLogger(__name__)

#: The model shipped with BFS2, trained on every CTC development dataset.
DEFAULT_MODEL_PATH = Path(__file__).with_name("models") / "tracking_scorer.json"

#: CSV values of ``track_link_model`` that switch the learned scorer off.
MODEL_OFF_VALUES = frozenset({"", "none", "off", "false", "0"})

#: Frames of the mother's track read for her pre-division history (see DIVISION_CONDENSATION_WINDOW).
HISTORY_FRAMES = 3
#: Matched neighbours whose displacement gives the local flow around a mother.
FLOW_NEIGHBOURS = 5

DIVISION_FEATURES: tuple[str, ...] = (
    "source_split",
    "centring",
    "between",
    "centring_peak",
    "between_peak",
    "sep_d1",
    "sep_d2",
    "sep_sisters",
    "area_d1",
    "area_d2",
    "conservation",
    "conservation_peak",
    "sisters",
    "parent_vs_peak",
    "parent_vs_median",
    "size_trend",
    "signal_conservation",
    "signal_d1",
    "signal_d2",
    "parent_brightness",
    "parent_texture",
    "border_d1",
    "border_d2",
    "border_parent",
    "track_age",
    "track_age_rel",
    "born_by_division",
    "speed",
    "flow",
    "flow_residual",
    "motion_residual",
    "app_d1",
    "app_d2",
    "app_sisters",
    "footprint_r",
    "footprint_r_rank",
    "cost_d1",
    "cost_d2",
    "alt_cost_d1",
    "alt_cost_d2",
    "d2_held",
    "density_prev",
    "nn_prev",
    "density_curr",
)


LINK_FEATURES: tuple[str, ...] = (
    "cost",
    "row_gap",
    "col_gap",
    "row_n",
    "col_n",
    "dist",
    "motion_residual",
    "flow_residual",
    "speed",
    "flow",
    "size_ratio",
    "size_vs_peak",
    "size_vs_median",
    "app",
    "border_prev",
    "border_curr",
    "track_age",
    "born_by_division",
    "density_prev",
    "nn_curr",
)


class TreeEnsemble:
    """A binary gradient-boosted tree ensemble exported from scikit-learn's HistGradientBoosting."""

    def __init__(self, spec: dict[str, Any]):
        self.features: tuple[str, ...] = tuple(spec["features"])
        self.threshold = float(spec.get("threshold", 0.5))
        self.baseline = float(spec["baseline"])
        self.trees = [
            tuple(np.asarray(t[k], dtype=dt) for k, dt in _TREE_FIELDS)  # type: ignore[call-overload]
            for t in spec["trees"]
        ]
        # The same trees as plain lists: a single candidate walks them faster in Python than numpy can.
        self._lists = [tuple(a.tolist() for a in tree) for tree in self.trees]

    def _one(self, x: list[float]) -> float:
        raw = self.baseline
        for feature, threshold, missing_left, left, right, leaf, value in self._lists:
            node = 0
            while not leaf[node]:
                v = x[feature[node]]
                node = left[node] if (missing_left[node] if v != v else v <= threshold[node]) else right[node]
            raw += value[node]
        return raw

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if len(x) == 1:
            return np.array([self._one(x[0].tolist())])
        raw = np.full(len(x), self.baseline)
        rows = np.arange(len(x))
        for feature, threshold, missing_left, left, right, leaf, value in self.trees:
            node = np.zeros(len(x), dtype=np.int64)
            while True:
                active = ~leaf[node]
                if not active.any():
                    break
                n = node[active]
                v = x[rows[active], np.maximum(feature[n], 0)]
                go_left = np.where(np.isnan(v), missing_left[n], v <= threshold[n])
                node[active] = np.where(go_left, left[n], right[n])
            raw += value[node]
        return raw

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """P(the candidate is real), one per row of ``x``."""
        return 1.0 / (1.0 + np.exp(-self.decision_function(x)))


_TREE_FIELDS = (
    ("feature", np.int64),
    ("threshold", np.float64),
    ("missing_left", bool),
    ("left", np.int64),
    ("right", np.int64),
    ("leaf", bool),
    ("value", np.float64),
)


def export_hist_gradient_boosting(model, features: Sequence[str], threshold: float = 0.5) -> dict[str, Any]:
    """JSON-serialisable spec of a fitted binary ``HistGradientBoostingClassifier``."""
    if getattr(model, "n_trees_per_iteration_", 1) != 1:
        raise ValueError("Only a binary HistGradientBoostingClassifier can be exported (one tree per iteration)")
    trees = []
    for (predictor,) in model._predictors:
        nodes = predictor.nodes
        if nodes["is_categorical"].any():
            raise ValueError("Categorical splits are not supported by TreeEnsemble")
        trees.append(
            {
                "feature": nodes["feature_idx"].astype(int).tolist(),
                "threshold": [float(v) for v in nodes["num_threshold"]],
                "missing_left": nodes["missing_go_to_left"].astype(bool).tolist(),
                "left": nodes["left"].astype(int).tolist(),
                "right": nodes["right"].astype(int).tolist(),
                "leaf": nodes["is_leaf"].astype(bool).tolist(),
                "value": [round(float(v), 6) for v in nodes["value"]],
            }
        )
    return {
        "features": list(features),
        "threshold": float(threshold),
        "baseline": float(np.ravel(model._baseline_prediction)[0]),
        "trees": trees,
    }


def load_tracking_scorer(setting: str | Path | None) -> dict[str, TreeEnsemble] | None:
    """The models named by a ``track_link_model`` value: None when off, else ``{"division": ...}``.

    ``"default"`` loads the shipped model; any other value is a path to a JSON written by
    ``scripts/train_tracking_scorer.py``. A model whose feature list differs from this module's
    is refused rather than evaluated on misaligned columns.
    """
    if setting is None or str(setting).strip().lower() in MODEL_OFF_VALUES:
        return None
    path = DEFAULT_MODEL_PATH if str(setting).strip().lower() == "default" else Path(str(setting)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"track_link_model: no model file at {path}. Set it to 'default' for the shipped model, "
            f"'none' to switch the learned scorer off, or a JSON written by scripts/train_tracking_scorer.py."
        )
    spec = json.loads(path.read_text(encoding="utf-8"))
    models = {}
    for kind, expected in (("division", DIVISION_FEATURES),):
        if kind not in spec:
            continue
        model = TreeEnsemble(spec[kind])
        if model.features != expected:
            raise ValueError(
                f"track_link_model {path}: the {kind} model was trained on features {list(model.features)}, "
                f"but this BFS2 computes {list(expected)}. Retrain it with scripts/train_tracking_scorer.py."
            )
        models[kind] = model
    logger.info("Learned tracking scorer loaded from %s (%s)", path, ", ".join(sorted(models)) or "no models")
    return models


#: Optional ``(row: dict) -> None`` receiving every scored division candidate; used by
#: scripts/train_tracking_scorer.py to harvest training data. None in normal runs.
CANDIDATE_RECORDER: Callable[[dict[str, Any]], None] | None = None
#: Optional ``(t, prev_labels, curr_labels, features) -> None`` receiving every candidate link of
#: a frame pair (features in LINK_FEATURES order); the link counterpart of CANDIDATE_RECORDER.
LINK_RECORDER: Callable[[int, np.ndarray, np.ndarray, np.ndarray], None] | None = None


def _spread(values: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(values - np.median(values)))) if len(values) else 0.0


def _signal(n: Nucleus) -> float | None:
    if n.intensity_mean is None or n.intensity_background is None:
        return None
    s = n.area * (n.intensity_mean - n.intensity_background)
    return s if s > 0 else None


def _ratio(a: float | None, b: float | None) -> float:
    return float(a / b) if a is not None and b else math.nan


class DivisionContext:
    """Per-frame-pair state the division features read; built once per ``_track_overlap`` call.

    ``cost_matrix`` rows index ``prev_nuclei`` and columns ``curr_nuclei``; ``row_to_curr`` holds the
    assignment's links (used for the local flow); ``footprint_r``/``link_r`` are the image
    footprint correlations of ``mitosis_detection.footprint_correlations`` (empty without images).
    """

    def __init__(
        self,
        prev_nuclei: list[Nucleus],
        curr_nuclei: list[Nucleus],
        cost_matrix: np.ndarray | None,
        row_to_curr: dict[int, int],
        tracks: dict[int, list[Nucleus]],
        z_scale: float,
        footprint_r: dict[int, float] | None = None,
        link_r: Sequence[float] = (),
    ):
        self.prev, self.curr = prev_nuclei, curr_nuclei
        self.cost = as_float64(cost_matrix)
        self.rows = {id(n): i for i, n in enumerate(prev_nuclei)}
        self.cols = {id(n): j for j, n in enumerate(curr_nuclei)}
        self.tracks = tracks
        self.z = float(z_scale or 1.0)
        self.footprint_r = footprint_r or {}
        self.link_r = np.sort(np.asarray(list(link_r), dtype=np.float64))
        scale = np.array([self.z, 1.0, 1.0])
        self.prev_xyz = np.array([n.centroid for n in prev_nuclei], dtype=np.float64).reshape(-1, 3) * scale
        self.curr_xyz = np.array([n.centroid for n in curr_nuclei], dtype=np.float64).reshape(-1, 3) * scale
        areas = [n.area for n in prev_nuclei if n.area]
        self.median_area = float(np.median(areas)) if areas else math.nan
        lengths = [len(tracks.get(n.track_id, ())) for n in prev_nuclei if n.track_id is not None]
        self.median_age = float(np.median(lengths)) if lengths else math.nan
        links = [(i, j) for i, j in row_to_curr.items() if 0 <= i < len(prev_nuclei) and 0 <= j < len(curr_nuclei)]
        self.link_rows = np.array([i for i, _ in links], dtype=np.int64)
        self.link_step = (
            self.curr_xyz[[j for _, j in links]] - self.prev_xyz[self.link_rows] if links else np.zeros((0, 3))
        )
        # Neighbour queries go through KD-trees (supersets, re-measured exactly): every candidate
        # division scanning every nucleus of both frames was quadratic in the nuclei a frame.
        self._prev_tree = cKDTree(self.prev_xyz)
        self._curr_tree = cKDTree(self.curr_xyz)
        self._link_tree = cKDTree(self.prev_xyz[self.link_rows])
        nuclei = [*prev_nuclei, *curr_nuclei]
        self.has_intensity = bool(nuclei) and all(n.intensity_mean is not None for n in nuclei)
        if self.has_intensity:
            self.spread_mean = _spread(np.array([n.intensity_mean for n in nuclei], dtype=np.float64))
            self.spread_std = _spread(np.array([n.intensity_std or 0.0 for n in nuclei], dtype=np.float64))

    @staticmethod
    def _near(tree: cKDTree, centre: np.ndarray, reach: float) -> np.ndarray:
        """The points ``tree`` puts within ``reach`` of ``centre`` (widened by a relative 1e-9), ascending."""
        return np.sort(np.asarray(tree.query_ball_point(centre, reach * (1 + 1e-9) + 1e-9), dtype=np.intp))

    def _flow(self, parent: Nucleus, p: np.ndarray) -> np.ndarray:
        """The median step of the FLOW_NEIGHBOURS links that start nearest ``p``, the parent's own link aside.

        The same links as sorting every link by its distance: the nearest ones by the tree, then every link
        the tree puts within the last one's distance, each measured as the full scan measured it. Only a
        tie at the cut-off, which the full sort breaks in its own order, falls back to the full scan.
        """
        if not len(self.link_rows):
            return np.zeros(3)
        own = self.rows.get(id(parent))
        n_links = len(self.link_rows)
        if n_links > FLOW_NEIGHBOURS + 1:
            _, first = self._link_tree.query(p, k=FLOW_NEIGHBOURS + 2)
            d = np.linalg.norm(self.prev_xyz[self.link_rows[first]] - p, axis=1)
            d = np.sort(d[self.link_rows[first] != own])
            near = self._near(self._link_tree, p, float(d[FLOW_NEIGHBOURS]))
            near = near[self.link_rows[near] != own]
            d = np.linalg.norm(self.prev_xyz[self.link_rows[near]] - p, axis=1)
            order = np.argsort(d, kind="stable")
            if d[order[FLOW_NEIGHBOURS - 1]] < d[order[FLOW_NEIGHBOURS]]:
                return np.median(self.link_step[near[order[:FLOW_NEIGHBOURS]]], axis=0)
        d = np.linalg.norm(self.prev_xyz[self.link_rows] - p, axis=1)
        order = [k for k in np.argsort(d) if self.link_rows[k] != own][:FLOW_NEIGHBOURS]
        return np.median(self.link_step[order], axis=0) if order else np.zeros(3)

    def _nearest_prev(self, p: np.ndarray, radius: float) -> float:
        """The least ``|prev - p| / radius`` above 1e-9 over the previous frame, NaN when there is none."""
        n = len(self.prev_xyz)
        if not n:
            return math.nan
        _, first = self._prev_tree.query(p, k=min(n, 8))
        d = np.linalg.norm(self.prev_xyz[np.atleast_1d(first)] - p, axis=1) / radius
        d = d[d > 1e-9]
        if not d.size:  # the nearest are all at p itself: scan the frame
            d = np.linalg.norm(self.prev_xyz - p, axis=1) / radius
            d = d[d > 1e-9]
            return float(d.min()) if len(d) else math.nan
        near = self._near(self._prev_tree, p, float(d.min()) * radius)
        d = np.linalg.norm(self.prev_xyz[near] - p, axis=1) / radius
        return float(d[d > 1e-9].min())

    def _xyz(self, n: Nucleus) -> np.ndarray:
        c = np.asarray(n.centroid, dtype=np.float64).copy()
        c[0] *= self.z
        return c

    def _appearance(self, a: Nucleus, b: Nucleus) -> float:
        if not self.has_intensity or not (self.spread_mean > 0 and self.spread_std > 0):
            return math.nan
        return float(
            np.hypot(
                (a.intensity_mean - b.intensity_mean) / self.spread_mean,  # type: ignore[operator]
                ((a.intensity_std or 0.0) - (b.intensity_std or 0.0)) / self.spread_std,
            )
        )

    def _cost(self, a: Nucleus, b: Nucleus) -> float:
        i, j = self.rows.get(id(a)), self.cols.get(id(b))
        if self.cost is None or i is None or j is None:
            return math.nan
        return float(min(self.cost[i, j], 2.0))

    def _alt_cost(self, parent: Nucleus, d: Nucleus) -> float:
        i, j = self.rows.get(id(parent)), self.cols.get(id(d))
        if self.cost is None or i is None or j is None or self.cost.shape[0] < 2:
            return math.nan
        if isinstance(self.cost, SparseCost):
            # The column's candidates bar row i, and the fill for any other row that is not one.
            rows, values = self.cost.column_entries(j)
            col = values[rows != i]
            if col.size < self.cost.shape[0] - 1:
                col = np.append(col, self.cost.fill)
        else:
            col = np.delete(self.cost[:, j], i)
        return float(min(col.min(), 2.0))

    def features(self, parent: Nucleus, d1: Nucleus, d2: Nucleus, source_split: bool) -> np.ndarray:
        """The DIVISION_FEATURES vector of ``parent -> {d1, d2}``; ``d1`` is the daughter the matcher linked."""
        track = self.tracks.get(parent.track_id, ()) if parent.track_id is not None else ()
        before = sorted(
            (n for n in track if n.timepoint <= parent.timepoint and n is not parent), key=attrgetter("timepoint")
        )
        history = [n for n in before if parent.timepoint - HISTORY_FRAMES < n.timepoint]
        peak = max([parent, *history], key=lambda n: n.area)
        radius = max(equivalent_radius(peak.area, parent.planar, max(self.z, 1e-12)), 1e-6)
        p, c1, c2 = self._xyz(parent), self._xyz(d1), self._xyz(d2)
        mid = 0.5 * (c1 + c2)
        axis = c2 - c1
        length2 = float(axis @ axis)

        def geometry(m: np.ndarray) -> tuple[float, float]:
            along = float((m - c1) @ axis) / length2 if length2 > 0 else 0.0
            return float(np.linalg.norm(mid - m)) / radius, min(along, 1.0 - along)

        centring, between = geometry(p)
        centring_peak, between_peak = geometry(self._xyz(peak))
        a_p = float(parent.area) or math.nan
        s_p, s_1, s_2 = _signal(parent), _signal(d1), _signal(d2)

        def brightness(n: Nucleus) -> float | None:
            if n.intensity_mean is None or n.intensity_background is None:
                return None
            return n.intensity_mean - n.intensity_background

        hist_b = [b for b in (brightness(n) for n in history) if b is not None and b > 0]
        b_p = brightness(parent)
        texture = [(n.intensity_std or 0.0) / b for n in history if (b := brightness(n)) is not None and b > 0]
        earlier = [n for n in before if n.timepoint <= parent.timepoint - HISTORY_FRAMES]
        speed = math.nan
        motion_residual = math.nan
        if before:
            step = p - self._xyz(before[-1])
            speed = float(np.linalg.norm(step)) / radius
            motion_residual = float(np.linalg.norm(mid - (p + step))) / radius

        flow = self._flow(parent, p)
        near_prev = self._near(self._prev_tree, p, 3.0 * radius)
        dist_prev = np.linalg.norm(self.prev_xyz[near_prev] - p, axis=1) / radius
        dist_prev = dist_prev[dist_prev > 1e-9]
        near_curr = self._near(self._curr_tree, mid, 3.0 * radius)
        dist_curr = np.linalg.norm(self.curr_xyz[near_curr] - mid, axis=1) / radius

        held = any(n.timepoint == parent.timepoint and n is not parent for n in self.tracks.get(d2.track_id, ()))
        r = self.footprint_r.get(parent.label_id)
        age = len(before) + 1
        f = {
            "source_split": float(source_split),
            "centring": centring,
            "between": between,
            "centring_peak": centring_peak,
            "between_peak": between_peak,
            "sep_d1": float(np.linalg.norm(c1 - p)) / radius,
            "sep_d2": float(np.linalg.norm(c2 - p)) / radius,
            "sep_sisters": math.sqrt(length2) / radius,
            "area_d1": d1.area / a_p,
            "area_d2": d2.area / a_p,
            "conservation": (d1.area + d2.area) / a_p,
            "conservation_peak": (d1.area + d2.area) / (peak.area or math.nan),
            "sisters": max(d1.area, d2.area) / max(min(d1.area, d2.area), 1),
            "parent_vs_peak": a_p / (peak.area or math.nan),
            "parent_vs_median": a_p / self.median_area,
            "size_trend": a_p / (earlier[-1].area or math.nan) if earlier else math.nan,
            "signal_conservation": _ratio((s_1 or 0.0) + (s_2 or 0.0), s_p) if s_1 and s_2 else math.nan,
            "signal_d1": _ratio(s_1, s_p),
            "signal_d2": _ratio(s_2, s_p),
            "parent_brightness": _ratio(b_p, float(np.median(hist_b))) if hist_b else math.nan,
            "parent_texture": (
                _ratio((parent.intensity_std or 0.0) / b_p, float(np.median(texture)))
                if texture and b_p is not None and b_p > 0
                else math.nan
            ),
            "border_d1": float(bool(d1.touches_border)),
            "border_d2": float(bool(d2.touches_border)),
            "border_parent": float(bool(parent.touches_border)),
            "track_age": float(min(age, 200)),
            "track_age_rel": age / self.median_age if self.median_age else math.nan,
            "born_by_division": float(parent.parent_id is not None),
            "speed": speed,
            "flow": float(np.linalg.norm(flow)) / radius,
            "flow_residual": float(np.linalg.norm(mid - (p + flow))) / radius,
            "motion_residual": motion_residual,
            "app_d1": self._appearance(parent, d1),
            "app_d2": self._appearance(parent, d2),
            "app_sisters": self._appearance(d1, d2),
            "footprint_r": math.nan if r is None else float(r),
            "footprint_r_rank": (
                float(np.searchsorted(self.link_r, r) / len(self.link_r))
                if r is not None and len(self.link_r)
                else math.nan
            ),
            "cost_d1": self._cost(parent, d1),
            "cost_d2": self._cost(parent, d2),
            "alt_cost_d1": self._alt_cost(parent, d1),
            "alt_cost_d2": self._alt_cost(parent, d2),
            "d2_held": float(held),
            "density_prev": float(np.count_nonzero(dist_prev < 3.0)),
            "nn_prev": self._nearest_prev(p, radius),
            "density_curr": float(np.count_nonzero(dist_curr < 3.0)),
        }
        return np.array([f[k] for k in DIVISION_FEATURES], dtype=np.float64)


class DivisionVetoer:
    """``(parent, d1, d2) -> bool``: True when the division model scores the candidate below its threshold.

    ``context`` is called lazily, once, on the first candidate. ``probability`` returns the score of a
    candidate this vetoer already judged (None for one it has not), so a caller choosing between
    competing divisions can rank them by the model without scoring them twice.
    """

    def __init__(self, model: TreeEnsemble | None, context: Callable[[], DivisionContext], source_split: bool):
        self.model, self.context, self.source_split = model, context, source_split
        self._built: list[DivisionContext] = []
        self._scored: dict[tuple[int, int, int], float] = {}

    def probability(self, parent: Nucleus, d1: Nucleus, d2: Nucleus) -> float | None:
        p = self._scored.get((id(parent), id(d1), id(d2)))
        return None if p is None or math.isnan(p) else p

    def __call__(self, parent: Nucleus, d1: Nucleus, d2: Nucleus) -> bool:
        model = self.model
        if not self._built:
            self._built.append(self.context())
        x = self._built[0].features(parent, d1, d2, self.source_split)
        p = float(model.predict_proba(x)[0]) if model is not None else math.nan
        self._scored[(id(parent), id(d1), id(d2))] = p
        if CANDIDATE_RECORDER is not None:
            CANDIDATE_RECORDER(
                {
                    "t": int(d1.timepoint),
                    "parent": int(parent.label_id),
                    "d1": int(d1.label_id),
                    "d2": int(d2.label_id),
                    "p": p,
                    **dict(zip(DIVISION_FEATURES, map(float, x), strict=True)),
                }
            )
        if model is not None and p < model.threshold:
            logger.debug(
                "T%s: division of track %s -> %s + %s vetoed by the learned scorer (p=%.3f < %.2f)",
                d1.timepoint,
                parent.track_id,
                d1.label_id,
                d2.label_id,
                p,
                model.threshold,
            )
            return True
        return False


def division_vetoer(
    models: dict[str, TreeEnsemble] | None, context: Callable[[], DivisionContext], source_split: bool
) -> DivisionVetoer | None:
    """The DivisionVetoer of the division model, or None when there is neither a division model nor a
    CANDIDATE_RECORDER, so a run without the learned scorer builds nothing."""
    model = (models or {}).get("division")
    if model is None and CANDIDATE_RECORDER is None:
        return None
    return DivisionVetoer(model, context, source_split)


def _last_step(n: Nucleus, tracks: dict[int, list[Nucleus]], scale: np.ndarray) -> np.ndarray | None:
    """The displacement of ``n``'s track into ``n`` (z-scaled), None when ``n`` starts its track."""
    track = tracks.get(n.track_id, ()) if n.track_id is not None else ()
    before = [m for m in track if m.timepoint < n.timepoint]
    if not before:
        return None
    last = max(before, key=attrgetter("timepoint"))
    return (np.asarray(n.centroid, dtype=np.float64) - np.asarray(last.centroid, dtype=np.float64)) * scale


def link_features(
    prev_nuclei: list[Nucleus],
    curr_nuclei: list[Nucleus],
    cost: np.ndarray,
    tracks: dict[int, list[Nucleus]],
    z_scale: float,
    threshold: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(rows, cols, features)`` of every candidate link (``cost < threshold``), LINK_FEATURES order."""
    cost = as_float64(cost)
    rows, cols = cost.below(threshold)[:2] if isinstance(cost, SparseCost) else np.nonzero(cost < threshold)
    if not len(rows):
        return rows, cols, np.zeros((0, len(LINK_FEATURES)))
    scale = np.array([float(z_scale or 1.0), 1.0, 1.0])
    xp = np.array([n.centroid for n in prev_nuclei], dtype=np.float64).reshape(-1, 3) * scale
    xc = np.array([n.centroid for n in curr_nuclei], dtype=np.float64).reshape(-1, 3) * scale
    radius = np.array(
        [max(equivalent_radius(n.area, n.planar, max(float(z_scale or 1.0), 1e-12)), 1e-6) for n in prev_nuclei]
    )
    area_p = np.array([float(n.area) for n in prev_nuclei])
    area_c = np.array([float(n.area) for n in curr_nuclei])
    peak = np.array(
        [
            max(
                [float(n.area)]
                + [
                    float(m.area)
                    for m in (tracks.get(n.track_id, ()) if n.track_id is not None else ())
                    if n.timepoint - HISTORY_FRAMES < m.timepoint <= n.timepoint
                ]
            )
            for n in prev_nuclei
        ]
    )
    steps = [_last_step(n, tracks, scale) for n in prev_nuclei]
    has_v = np.array([v is not None for v in steps])
    vel = np.array([v if v is not None else np.zeros(3) for v in steps]).reshape(-1, 3)
    # Local flow: the median last step of the nearest previous nuclei (not itself) that have one.
    flow = np.zeros_like(xp)
    moving = np.flatnonzero(has_v)
    if len(moving):
        k = min(FLOW_NEIGHBOURS + 1, len(moving))
        _, near = cKDTree(xp[moving]).query(xp, k)
        near = np.asarray(near).reshape(len(xp), k)
        for i in range(len(xp)):
            others = [moving[q] for q in near[i] if moving[q] != i][:FLOW_NEIGHBOURS]
            if others:
                flow[i] = np.median(vel[others], axis=0)
    c = cost[rows, cols]

    def gap(key: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Per candidate: cost minus the best OTHER candidate sharing ``key`` (NaN without one), and the count."""
        order = np.lexsort((c, key))
        k, v = key[order], c[order]
        start = np.r_[True, k[1:] != k[:-1]]
        first = np.maximum.accumulate(np.where(start, np.arange(len(k)), 0))
        best = v[first]
        count = np.bincount(key, minlength=n)
        has_second = count[k] >= 2
        second = np.where(has_second, v[np.minimum(first + 1, len(v) - 1)], np.nan)
        other = np.where(np.arange(len(k)) == first, second, best)
        out = np.empty(len(k))
        out[order] = v - other
        return out, count[key].astype(float)

    row_gap, row_n = gap(rows, len(prev_nuclei))
    col_gap, col_n = gap(cols, len(curr_nuclei))

    move = xc[cols] - xp[rows]
    r_i = radius[rows]
    nuclei = [*prev_nuclei, *curr_nuclei]
    app = np.full(len(rows), np.nan)
    if nuclei and all(n.intensity_mean is not None for n in nuclei):
        mean_p = np.array([n.intensity_mean for n in prev_nuclei], dtype=np.float64)
        mean_c = np.array([n.intensity_mean for n in curr_nuclei], dtype=np.float64)
        std_p = np.array([n.intensity_std or 0.0 for n in prev_nuclei], dtype=np.float64)
        std_c = np.array([n.intensity_std or 0.0 for n in curr_nuclei], dtype=np.float64)
        s_m, s_s = _spread(np.r_[mean_p, mean_c]), _spread(np.r_[std_p, std_c])
        if s_m > 0 and s_s > 0:
            app = np.hypot((mean_p[rows] - mean_c[cols]) / s_m, (std_p[rows] - std_c[cols]) / s_s)
    density = cKDTree(xp).query_ball_point(xp, 3.0 * radius, return_length=True) - 1
    nn_c = cKDTree(xc).query(xc, 2)[0][:, 1] if len(xc) > 1 else np.full(len(xc), np.inf)
    ages = np.array(
        [min(len(tracks.get(n.track_id, ())) if n.track_id is not None else 1, 200) for n in prev_nuclei], dtype=float
    )
    f = {
        "cost": c,
        "row_gap": row_gap,
        "col_gap": col_gap,
        "row_n": row_n,
        "col_n": col_n,
        "dist": np.linalg.norm(move, axis=1) / r_i,
        "motion_residual": np.where(has_v[rows], np.linalg.norm(move - vel[rows], axis=1) / r_i, np.nan),
        "flow_residual": np.linalg.norm(move - flow[rows], axis=1) / r_i,
        "speed": np.where(has_v[rows], np.linalg.norm(vel[rows], axis=1) / r_i, np.nan),
        "flow": np.linalg.norm(flow[rows], axis=1) / r_i,
        "size_ratio": np.log(np.maximum(area_c[cols], 1) / np.maximum(area_p[rows], 1)),
        "size_vs_peak": np.log(np.maximum(area_c[cols], 1) / np.maximum(peak[rows], 1)),
        "size_vs_median": area_c[cols] / max(float(np.median(area_c)), 1.0),
        "app": app,
        "border_prev": np.array([float(bool(prev_nuclei[i].touches_border)) for i in rows]),
        "border_curr": np.array([float(bool(curr_nuclei[j].touches_border)) for j in cols]),
        "track_age": ages[rows],
        "born_by_division": np.array([float(prev_nuclei[i].parent_id is not None) for i in rows]),
        "density_prev": np.asarray(density, dtype=float)[rows],
        "nn_curr": np.where(np.isfinite(nn_c[cols]), nn_c[cols] / r_i, np.nan),
    }
    return rows, cols, np.column_stack([f[k] for k in LINK_FEATURES])


def link_candidate_observer(
    prev_nuclei: list[Nucleus],
    curr_nuclei: list[Nucleus],
    tracks: dict[int, list[Nucleus]],
    z_scale: float,
    threshold: float = 1.0,
) -> Callable[[np.ndarray], None] | None:
    """``cost -> None`` handing every candidate link of the frame pair to LINK_RECORDER, or None without one.

    Training-data harvest only: no link model is applied. Evaluated leave-one-dataset-out, a
    link model trained on these features re-ranked near-tie links for the better on the
    fluorescence and phase-contrast datasets and for the worse on both brightfield ones
    (scripts/train_tracking_scorer.py ``train`` reports it), so the assignment step is unchanged.
    """
    if LINK_RECORDER is None:
        return None
    recorder = LINK_RECORDER

    def observe(cost: np.ndarray) -> None:
        rows, cols, x = link_features(prev_nuclei, curr_nuclei, cost, tracks, z_scale, threshold)
        if len(rows) and curr_nuclei:
            recorder(
                int(curr_nuclei[0].timepoint),
                np.array([prev_nuclei[i].label_id for i in rows]),
                np.array([curr_nuclei[j].label_id for j in cols]),
                x,
            )

    return observe
