"""Head-to-head classifier benchmark: score feature sets on the same scene-grouped folds.

The question this answers is "do feature set A and feature set B classify the annotated
objects equally well?", asked so the answer is a number with a confidence interval rather
than an impression. Three things make the comparison fair, and each is a design rule here:

* **Scene-grouped folds.** Neighbouring nuclei in one field of view share illumination,
  focus and density, so a fold that puts some of a scene's cells in training and the rest in
  test scores the scene, not the classifier. ``StratifiedGroupKFold`` on ``scene_id`` keeps a
  scene whole on one side.
* **The SAME folds for every set.** Folds are drawn once per repeat from the labels and scenes
  alone, before any feature set is looked at, so the per-fold differences between two sets are
  paired and their spread is the comparison's real noise.
* **The SAME rows for every set.** An object a set cannot describe (no embedding row, say) is
  dropped from every set, never only from the one that lacks it.

Every set is scored by the project's ``ClassifierTrainer`` (the gold random forest's
hyperparameters when its pickle is given) plus the two standard self-supervised read-outs: a
logistic-regression linear probe and a k-nearest-neighbour vote (k=10, cosine). Imputation
(median) and standardisation are fitted on each training fold only.

A label-efficiency curve (``train_fractions``) trains on a subsample of every training fold:
whole scenes, chosen to keep the fold's class mix, and every class the fold holds keeps at least
one scene. The test fold is never touched, so the scores at different fractions are paired on
identical test objects, and the fraction kept is reported in nuclei as well as scenes.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import pickle
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from bfs2.classification.annotations import AnnotationManager
from bfs2.classification.classifier_trainer import ClassifierTrainer, inject_balanced_class_weight
from bfs2.classification.feature_loader import FeatureLoader, feature_family_columns

logger = logging.getLogger(__name__)

KEY_COLUMNS = ["scene_id", "timepoint", "object_id"]

# Prophase has 16 labels on the 8816 plate, too few to score per fold, so the coarse scheme
# folds every mitotic stage into one class.
DEFAULT_MERGE_CLASSES: dict[str, str] = {
    "interphase": "interphase",
    "prophase": "mitotic",
    "prometaphase": "mitotic",
    "metaphase": "mitotic",
    "anaphase": "mitotic",
    "telophase": "mitotic",
    "apoptotic": "apoptotic",
}

# The SSL read-outs scored for every set next to the primary model.
LINEAR_PROBE = "linear_probe"
KNN = "knn"
_PROBES: dict[str, tuple[str, dict[str, Any]]] = {
    LINEAR_PROBE: ("logistic_regression", {"C": 1.0, "max_iter": 5000, "class_weight": "balanced"}),
    KNN: ("knn", {"n_neighbors": 10, "metric": "cosine", "weights": "uniform"}),
}

HEADLINE_METRICS = ["accuracy", "balanced_accuracy", "macro_f1"]

# Columns a label-efficiency run adds. A run at the single default fraction 1.0 writes its
# files without them, byte for byte as before the option existed.
FRACTION_COLUMNS = [
    "train_fraction",
    "train_fraction_b",
    "n_train_full",
    "n_train_scenes",
    "train_scene_fraction",
    "train_nucleus_fraction",
]


@dataclass(frozen=True)
class BenchmarkResult:
    """Tables written by :func:`run_classifier_benchmark`, also returned in memory."""

    out_dir: Path
    summary: pd.DataFrame
    folds: pd.DataFrame
    pairwise: pd.DataFrame
    predictions: pd.DataFrame
    feature_sets: dict[str, list[str]]
    class_names: list[str]
    n_objects: int
    n_scenes: int
    n_unmatched_annotations: int
    files: list[Path] = field(default_factory=list)


def parse_merge_classes(value: str | Mapping[str, str] | Sequence[str] | None) -> dict[str, str] | None:
    """``"default"`` -> :data:`DEFAULT_MERGE_CLASSES`; ``"a=x,b=y"`` (or Fire's tuple) -> a mapping."""
    if value is None or isinstance(value, Mapping):
        return dict(value) if value is not None else None
    text = value if isinstance(value, str) else ",".join(map(str, value))
    text = text.strip()
    if not text or text.lower() in {"none", "false"}:
        return None
    if text.lower() == "default":
        return dict(DEFAULT_MERGE_CLASSES)
    mapping: dict[str, str] = {}
    for item in text.split(","):
        source, sep, target = item.partition("=")
        if not sep or not source.strip() or not target.strip():
            raise ValueError(
                f"merge_classes entry {item!r} is not 'class=coarse_class'. "
                "Pass 'default' or e.g. 'prophase=mitotic,metaphase=mitotic,interphase=interphase'."
            )
        mapping[source.strip()] = target.strip()
    return mapping


def _as_names(value: str | Iterable[str]) -> list[str]:
    items = value.split(",") if isinstance(value, str) else [str(v) for v in value]
    return [item.strip() for item in items if item.strip()]


def _read_table(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def _normalize_keys(frame: pd.DataFrame, what: str) -> pd.DataFrame:
    missing = [c for c in KEY_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{what} lacks key column(s) {missing}; every table must be keyed {KEY_COLUMNS}.")
    out = frame.copy()
    out["scene_id"] = out["scene_id"].fillna("").astype(str)
    out["timepoint"] = pd.to_numeric(out["timepoint"], errors="raise").astype(int)
    out["object_id"] = pd.to_numeric(out["object_id"], errors="raise").astype(int)
    return out


def _load_labels(annotations: str | Path | AnnotationManager) -> tuple[pd.DataFrame, list[str]]:
    """Labelled keys, and the template's class order."""
    manager = annotations if isinstance(annotations, AnnotationManager) else AnnotationManager.load(annotations)
    frame = manager.to_dataframe()
    if frame.empty:
        raise ValueError("The annotation file holds no annotations.")
    frame = _normalize_keys(frame, "Annotations")
    frame = frame.loc[frame["label"].astype(str) != "unlabeled", [*KEY_COLUMNS, "label"]]
    frame["label"] = frame["label"].astype(str)
    conflicts = frame.drop_duplicates()[frame.drop_duplicates().duplicated(KEY_COLUMNS, keep=False)]
    if len(conflicts):
        raise ValueError(
            f"{len(conflicts)} annotations share a key {KEY_COLUMNS} with different labels, "
            f"e.g. {conflicts.head(2).to_dict('records')}. Correct them before benchmarking."
        )
    return frame.drop_duplicates(KEY_COLUMNS), list(manager.class_names)


def _join_extra_tables(labelled: pd.DataFrame, extra_tables: Sequence[str | Path | pd.DataFrame]) -> pd.DataFrame:
    for index, source in enumerate(extra_tables):
        name = source if not isinstance(source, pd.DataFrame) else f"extra_tables[{index}]"
        extra = _normalize_keys(_read_table(source), f"Extra table {name}")
        duplicated = int(extra.duplicated(KEY_COLUMNS).sum())
        if duplicated:
            raise ValueError(f"Extra table {name} has {duplicated} duplicate {KEY_COLUMNS} rows; keys must be unique.")
        clashes = sorted((set(extra.columns) - set(KEY_COLUMNS)) & set(labelled.columns))
        if clashes:
            raise ValueError(
                f"Extra table {name} repeats column(s) already in the feature table: {clashes[:5]}"
                f"{' ...' if len(clashes) > 5 else ''}. Drop them from one of the tables."
            )
        labelled = labelled.merge(extra, on=KEY_COLUMNS, how="left")
        logger.info(f"Joined {len(extra.columns) - len(KEY_COLUMNS)} columns from {name}")
    return labelled


def _gold_bundle(gold_model: str | Path) -> tuple[ClassifierTrainer, dict[str, Any] | None]:
    """The gold pickle through its own loader, plus its stored training metrics."""
    trainer = ClassifierTrainer.load(gold_model)
    with open(gold_model, "rb") as handle:
        training_result = pickle.load(handle).get("training_result")
    return trainer, training_result if isinstance(training_result, dict) else None


def resolve_feature_sets(
    names: Sequence[str], feature_columns: Sequence[str], gold_features: Sequence[str] | None = None
) -> dict[str, list[str]]:
    """Map set names onto columns. ``a+b`` is the union of named sets, in table order.

    ``gpu``/``cp``/``emb`` are the ``gpu_``/``cp_``/``emb_`` families, ``emb:<model>`` one
    model's ``emb_<model>_<i>`` columns, ``all`` every feature column, ``gold`` exactly the
    gold pickle's ``feature_names``.
    """
    columns = list(feature_columns)

    def single(name: str) -> list[str]:
        if name == "all":
            return columns
        if name == "gold":
            if gold_features is None:
                raise ValueError("Feature set 'gold' needs the gold model pickle (gold_model=...).")
            missing = [c for c in gold_features if c not in set(columns)]
            if missing:
                raise ValueError(
                    f"{len(missing)} of the gold model's {len(gold_features)} features are not in the "
                    f"feature table, e.g. {missing[:3]}. Use the feature table the model was trained on."
                )
            return list(gold_features)
        try:
            return feature_family_columns(columns, name)
        except ValueError:
            raise ValueError(
                f"Unknown feature set {name!r}. Use gpu, cp, emb, emb:<model>, all, gold, or a+b unions."
            ) from None

    resolved: dict[str, list[str]] = {}
    for name in names:
        wanted = {c for part in name.split("+") for c in single(part.strip())}
        selected = [c for c in columns if c in wanted]
        if not selected:
            families = sorted({c.split("_", 1)[0] for c in columns})
            raise ValueError(f"Feature set {name!r} matches no feature column. Families present: {families}")
        resolved[name] = selected
    return resolved


def make_folds(
    y: np.ndarray, groups: np.ndarray, folds: int, repeats: int, seed: int
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """``(repeat, fold, train_idx, test_idx)``: stratified, scene-grouped, reshuffled per repeat."""
    n_groups = len(np.unique(groups))
    if n_groups < folds:
        raise ValueError(f"{folds} folds need at least {folds} scenes; the labels cover {n_groups}.")
    splits = []
    for repeat in range(repeats):
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed + repeat)
        for fold, (train, test) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
            splits.append((repeat, fold, train, test))
    return splits


def parse_train_fractions(value: str | float | Sequence[str | float] | None) -> list[float]:
    """``"0.1,0.25,1.0"`` (or Fire's tuple, or one number) -> sorted unique fractions in (0, 1]."""
    if value is None:
        return [1.0]
    if isinstance(value, (int, float)):
        items: list[str | float] = [value]
    else:
        text = value if isinstance(value, str) else ",".join(map(str, value))
        items = [item for item in text.split(",") if item.strip()]
    try:
        fractions = sorted({float(item) for item in items})
    except ValueError:
        raise ValueError(
            f"train_fractions {value!r} is not a comma-separated list of numbers, e.g. 0.1,0.25,0.5,1.0"
        ) from None
    bad = [f for f in fractions if not 0.0 < f <= 1.0]
    if bad:
        raise ValueError(f"train_fractions must lie in (0, 1]; got {bad}.")
    return fractions or [1.0]


def _scene_sequence(counts: np.ndarray, rng: np.random.Generator) -> tuple[list[int], int]:
    """Training scenes in the order a subsample takes them, and how many lead for class coverage.

    ``counts`` is scenes x classes. The leading scenes give every class the fold holds one scene,
    rarest class first, each the first holder in a random order. Every later step adds the scene
    (first in that random order on a tie) that brings the kept class mix closest to the whole
    fold's. A subsample is a prefix of this sequence, so smaller fractions nest in larger ones.
    """
    shuffled = rng.permutation(counts.shape[0])
    holders = counts[shuffled] > 0
    present = counts.sum(axis=0) > 0
    covered = np.zeros(counts.shape[1], dtype=bool)
    sequence: list[int] = []
    for c in np.argsort(holders.sum(axis=0), kind="stable"):
        if present[c] and not covered[c]:
            pick = int(shuffled[np.flatnonzero(holders[:, c])[0]])
            sequence.append(pick)
            covered |= counts[pick] > 0
    n_cover = len(sequence)
    target = counts.sum(axis=0) / counts.sum()
    chosen = set(sequence)
    remaining = [int(s) for s in shuffled if int(s) not in chosen]
    kept = counts[sequence].sum(axis=0)
    while remaining:
        candidates = kept + counts[remaining]
        cost = ((candidates / candidates.sum(axis=1, keepdims=True) - target) ** 2).sum(axis=1)
        best = int(np.argmin(cost))
        kept = candidates[best]
        sequence.append(remaining.pop(best))
    return sequence, n_cover


def subsample_training_fold(
    y: np.ndarray, groups: np.ndarray, train: np.ndarray, fractions: Sequence[float], rng: np.random.Generator
) -> dict[float, np.ndarray]:
    """Training rows kept at each fraction: whole scenes, ``round(fraction * scenes)`` of them.

    Fraction 1.0 is ``train`` itself. Below it the scenes come from :func:`_scene_sequence`, so the
    class mix follows the full training fold and every class it holds keeps at least one scene,
    even where that takes more scenes than the fraction allows. Rows keep their order in ``train``.
    """
    subsets = {fraction: train for fraction in fractions if fraction >= 1.0}
    partial = [fraction for fraction in fractions if fraction < 1.0]
    if not partial:
        return subsets
    scenes, inverse = np.unique(groups[train], return_inverse=True)
    counts = np.zeros((scenes.size, int(y.max()) + 1))
    np.add.at(counts, (inverse, y[train]), 1)
    sequence, n_cover = _scene_sequence(counts, rng)
    for fraction in partial:
        n_keep = max(n_cover, 1, int(round(fraction * scenes.size)))
        subsets[fraction] = train[np.isin(inverse, sequence[:n_keep])]
    return subsets


def _model_specs(model_type: str, model_params: dict[str, Any] | None) -> dict[str, tuple[str, dict[str, Any] | None]]:
    """The primary model and the probes. Gold hyperparameters are used exactly as stored."""
    if model_type in _PROBES:
        raise ValueError(
            f"model_type {model_type!r} collides with the {model_type!r} probe scored for every set; "
            f"choose another primary model (e.g. random_forest)."
        )
    params = dict(model_params) if model_params is not None else inject_balanced_class_weight(model_type, None)[0]
    return {model_type: (model_type, params), **_PROBES}


def _fit_predict(
    model_type: str,
    params: dict[str, Any] | None,
    random_state: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    class_names: list[str],
    feature_names: list[str],
) -> np.ndarray:
    """Global class codes predicted for ``X_test``.

    A training fold can miss a rare class, and some estimators (xgboost) refuse labels that are
    not ``0..m-1``, so the fold's classes are encoded contiguously and decoded afterwards.
    """
    trainer = ClassifierTrainer(model_type=model_type, model_params=params, random_state=random_state)
    present = np.unique(y_train)
    # The trainer logs per-fit training-set metrics and small-class advice meant for its own CV,
    # which is off here; across hundreds of fits that is only noise.
    trainer_log = logging.getLogger("bfs2.classification.classifier_trainer")
    level = trainer_log.level
    trainer_log.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            trainer.fit(
                X_train,
                np.searchsorted(present, y_train),
                class_names=[class_names[c] for c in present],
                feature_names=feature_names,
                compute_cv=False,
            )
        return present[np.asarray(trainer.predict(X_test)).astype(int)]
    finally:
        trainer_log.setLevel(level)


def _fold_metrics(truth: np.ndarray, predicted: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    """Fold metrics. A class with no test rows has NaN recall, not 0, and stays out of macro F1.

    Scene-grouped folds routinely leave a rare class out of a test fold; scoring it 0 there
    would pull every per-class and macro mean down for a class the fold never asked about.
    """
    labels = list(range(len(class_names)))
    scored = sorted(set(np.unique(truth).tolist()) | set(np.unique(predicted).tolist()))
    precision = precision_score(truth, predicted, labels=labels, average=None, zero_division=np.nan)
    recall = recall_score(truth, predicted, labels=labels, average=None, zero_division=np.nan)
    row: dict[str, Any] = {
        "n_test": int(truth.size),
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=scored, average="macro", zero_division=0)),
    }
    for index, name in enumerate(class_names):
        row[f"precision_{name}"] = float(precision[index])
        row[f"recall_{name}"] = float(recall[index])
    row["confusion"] = json.dumps(confusion_matrix(truth, predicted, labels=labels).tolist())
    return row


def _bootstrap_ci(values: np.ndarray, n_bootstrap: int, rng: np.random.Generator) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    means = values[rng.integers(0, values.size, size=(n_bootstrap, values.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _corrected_t(values: np.ndarray, test_train_ratio: float) -> tuple[float, float, float]:
    """95% CI and two-sided p for a mean over repeated CV folds (Nadeau & Bengio 2003).

    Folds from different repeats re-split the same objects, so their scores are correlated and
    the plain variance of the mean (``s^2 / J``) is too small; the corrected resampled t-test
    inflates it to ``(1/J + n_test/n_train) * s^2``. The percentile bootstrap over the same
    ``J`` values ignores that correlation and is reported beside it only for reference.
    """
    from scipy.stats import t

    values = values[~np.isnan(values)]
    if values.size < 2:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    se = float(np.sqrt((1.0 / values.size + test_train_ratio) * values.var(ddof=1)))
    if se == 0.0:
        return mean, mean, 1.0 if mean == 0.0 else 0.0
    half = float(t.ppf(0.975, values.size - 1)) * se
    return mean - half, mean + half, float(2.0 * t.sf(abs(mean) / se, values.size - 1))


def _mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> tuple[int, int, float]:
    """Exact two-sided McNemar: ``(a right & b wrong, a wrong & b right, p)``."""
    from scipy.stats import binomtest

    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    p = 1.0 if only_a + only_b == 0 else float(binomtest(only_a, only_a + only_b, 0.5).pvalue)
    return only_a, only_b, p


def _require_output_dependencies() -> None:
    """Refuse up front when an output writer is missing, not after every fold has run."""
    missing = []
    if importlib.util.find_spec("matplotlib") is None:
        missing.append("matplotlib (confusion_<set>.png): install bfs2[benchmark]")
    if importlib.util.find_spec("pyarrow") is None and importlib.util.find_spec("fastparquet") is None:
        missing.append("pyarrow or fastparquet (predictions.parquet): install bfs2[analytics]")
    if missing:
        raise ImportError("The classifier benchmark cannot write its outputs. Missing: " + "; ".join(missing))


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9+_.-]", "_", name)


def _summarize(folds_df: pd.DataFrame, metrics: list[str], n_bootstrap: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for (set_name, model, fraction), group in folds_df.groupby(["feature_set", "model", "train_fraction"], sort=False):
        ratio = _test_train_ratio(group)
        realised = float(group["train_nucleus_fraction"].mean())
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            values = values[~np.isnan(values)]
            low, high, _ = _corrected_t(values, ratio)
            boot_low, boot_high = _bootstrap_ci(values, n_bootstrap, rng)
            rows.append(
                {
                    "feature_set": set_name,
                    "model": model,
                    "train_fraction": fraction,
                    # Mean share of the full training fold's nuclei the subsample kept.
                    "train_nucleus_fraction": realised,
                    "metric": metric,
                    "mean": float(values.mean()) if values.size else float("nan"),
                    "sd": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
                    "ci_low": low,
                    "ci_high": high,
                    "bootstrap_ci_low": boot_low,
                    "bootstrap_ci_high": boot_high,
                    # Folds whose test half held the class at all, for per-class metrics.
                    "n_folds": int(values.size),
                }
            )
    return pd.DataFrame(rows)


def _test_train_ratio(folds_df: pd.DataFrame) -> float:
    return float(folds_df["n_test"].mean() / folds_df["n_train"].mean())


def _pairwise(
    folds_df: pd.DataFrame,
    predictions: pd.DataFrame,
    set_names: list[str],
    fractions: list[float],
    n_bootstrap: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Every pair of sets within each fraction, then each set at each fraction against itself at 1.0.

    Both comparisons are paired on identical test folds; the second is the cost of fewer labels.
    """
    comparisons = [(f, f, a, b) for f in fractions for a, b in combinations(set_names, 2)]
    if 1.0 in fractions:
        comparisons += [(f, 1.0, s, s) for f in fractions if f != 1.0 for s in set_names]
    rows = []
    for model in folds_df["model"].unique():
        per_model = folds_df[folds_df["model"] == model]
        model_predictions = predictions[predictions["model"] == model]
        for fraction_a, fraction_b, set_a, set_b in comparisons:
            a = per_model[(per_model["feature_set"] == set_a) & (per_model["train_fraction"] == fraction_a)]
            b = per_model[(per_model["feature_set"] == set_b) & (per_model["train_fraction"] == fraction_b)]
            a, b = a.set_index(["repeat", "fold"]), b.set_index(["repeat", "fold"])
            pa = model_predictions[
                (model_predictions["feature_set"] == set_a) & (model_predictions["train_fraction"] == fraction_a)
            ]
            pb = model_predictions[
                (model_predictions["feature_set"] == set_b) & (model_predictions["train_fraction"] == fraction_b)
            ]
            keys = ["repeat", *KEY_COLUMNS]
            paired = pa.merge(pb, on=keys, suffixes=("_a", "_b"))
            tests = [
                _mcnemar(
                    (r["predicted_a"] == r["truth_a"]).to_numpy(),
                    (r["predicted_b"] == r["truth_b"]).to_numpy(),
                )
                for _, r in paired.groupby("repeat")
            ]
            ratio = _test_train_ratio(a)
            for metric in HEADLINE_METRICS:
                diff = (a[metric] - b.loc[a.index, metric]).to_numpy(dtype=float)
                low, high, p = _corrected_t(diff, ratio)
                boot_low, boot_high = _bootstrap_ci(diff, n_bootstrap, rng)
                rows.append(
                    {
                        "model": model,
                        "train_fraction": fraction_a,
                        "train_fraction_b": fraction_b,
                        "set_a": set_a,
                        "set_b": set_b,
                        "metric": metric,
                        "mean_diff": float(np.mean(diff)),
                        "ci_low": low,
                        "ci_high": high,
                        "p_corrected_t": p,
                        "bootstrap_ci_low": boot_low,
                        "bootstrap_ci_high": boot_high,
                        "n_folds": int(diff.size),
                        # Repeat 0 scores every object exactly once; the median over repeats
                        # shows whether that one split is representative.
                        "mcnemar_a_only_correct": tests[0][0],
                        "mcnemar_b_only_correct": tests[0][1],
                        "mcnemar_p": tests[0][2],
                        "mcnemar_p_median_over_repeats": float(np.median([t[2] for t in tests])),
                    }
                )
    return pd.DataFrame(rows)


def _plot_confusions(
    predictions: pd.DataFrame, set_name: str, models: list[str], class_names: list[str], path: Path, label: str = ""
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(range(len(class_names)))
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.2), squeeze=False)
    for ax, model in zip(axes[0], models, strict=True):
        rows = predictions[(predictions["feature_set"] == set_name) & (predictions["model"] == model)]
        counts = confusion_matrix(rows["truth"], rows["predicted"], labels=labels)
        totals = counts.sum(axis=1, keepdims=True)
        fractions = np.divide(counts, totals, out=np.zeros(counts.shape, dtype=float), where=totals > 0)
        ax.imshow(fractions, vmin=0.0, vmax=1.0, cmap="Blues")
        for i in labels:
            for j in labels:
                colour = "white" if fractions[i, j] > 0.5 else "black"
                ax.text(j, i, f"{fractions[i, j]:.2f}", ha="center", va="center", fontsize=7, color=colour)
        ax.set_xticks(labels, class_names, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(labels, class_names, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("annotated")
        ax.set_title(model, fontsize=9)
    fig.suptitle(f"{set_name}{label}: row-normalised confusion, all repeats pooled", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _ungrouped_reference(
    X: np.ndarray, y: np.ndarray, model_type: str, params: dict[str, Any] | None, class_names: list[str], seed: int
) -> dict[str, float]:
    """One 5-fold stratified split that ignores scenes: how the GUI's training report scores."""
    truth, predicted = [], []
    for train, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y):
        X_train, X_test = _preprocess(X[train], X[test])
        predicted.append(
            _fit_predict(model_type, params, seed, X_train, y[train], X_test, class_names, ["f"] * X.shape[1])
        )
        truth.append(y[test])
    all_truth, all_predicted = np.concatenate(truth), np.concatenate(predicted)
    return {
        "accuracy": float(accuracy_score(all_truth, all_predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(all_truth, all_predicted)),
    }


def _preprocess(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(X_train))
    return X_train, scaler.transform(imputer.transform(X_test))


def _fmt(summary: pd.DataFrame, set_name: str, model: str, metric: str) -> str:
    row = summary[(summary.feature_set == set_name) & (summary.model == model) & (summary.metric == metric)]
    if row.empty:
        return ""
    r = row.iloc[0]
    return f"{r['mean']:.3f} ± {r['sd']:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"


def _write_report(
    path: Path,
    result: BenchmarkResult,
    context: dict[str, Any],
    models: list[str],
    primary: str,
) -> None:
    fractions: list[float] = context["train_fractions"]
    curve = fractions != [1.0]
    lines = [
        "# Classifier benchmark",
        "",
        f"- Annotations: `{context['annotations']}`",
        f"- Features: `{context['features']}`",
        *[f"- Extra table: `{t}`" for t in context["extra_tables"]],
        f"- Objects scored: {result.n_objects} over {result.n_scenes} scenes "
        f"({result.n_unmatched_annotations} annotations had no feature row"
        f"{', ' + str(context['n_dropped']) + ' dropped for a missing feature set' if context['n_dropped'] else ''})",
        f"- Folds: {context['folds']} scene-grouped stratified folds x {context['repeats']} repeats "
        f"(seed {context['seed']}), identical for every set",
        f"- Classes: {', '.join(f'{n} {c}' for n, c in context['class_counts'].items())}",
        f"- {primary} parameters: `{json.dumps(context['model_params'], default=str)}`",
        "- Preprocessing: median imputation and per-dimension standardisation, both fitted on each "
        "training fold only, for every feature set and every model (kNN and linear probe included)",
    ]
    if context["merge_classes"]:
        lines.append(f"- merge_classes: `{json.dumps(context['merge_classes'])}`")
    if curve:
        lines.append(
            f"- Training fractions: {', '.join(f'{f:g}' for f in fractions)} of each training fold's scenes, "
            "whole scenes kept to the fold's class mix, every class the fold holds keeping at least one "
            "scene; test folds untouched, so fractions are paired on identical test objects"
        )
    lines += [
        "",
        "Mean ± sd over folds [95% CI of the mean, corrected resampled t (Nadeau & Bengio), which",
        "accounts for repeats re-splitting the same objects]. Per-class metrics average only the folds",
        "whose test half held that class.",
        "",
    ]
    if curve:
        # The subsample is the same for every set and model; one of them describes it.
        first = result.folds[
            (result.folds.feature_set == next(iter(result.feature_sets))) & (result.folds.model == primary)
        ]
        lines += [
            "## Training subsample",
            "",
            "| train fraction | scenes kept (mean) | scene fraction (mean) | nuclei kept (mean) | "
            "nucleus fraction (mean [min, max]) |",
            "|---:|---:|---:|---:|---|",
        ]
        for fraction, group in first.groupby("train_fraction", sort=True):
            share = group["train_nucleus_fraction"]
            lines.append(
                f"| {fraction:g} | {group['n_train_scenes'].mean():.1f} | {group['train_scene_fraction'].mean():.3f} | "
                f"{group['n_train'].mean():.1f} | {share.mean():.3f} [{share.min():.3f}, {share.max():.3f}] |"
            )
        lines.append("")
    for fraction in fractions:
        heading = "##"
        summary = result.summary[result.summary.train_fraction == fraction]
        pairwise = result.pairwise
        if not pairwise.empty:  # one set at one fraction has no pairs, and no columns
            pairwise = pairwise[pairwise.train_fraction == fraction]
        if curve:
            lines += [f"## Training fraction {fraction:g}", ""]
            heading = "###"
        lines += _report_section(heading, summary, pairwise, result, context, models, primary, fraction)
    path.write_text("\n".join(lines), encoding="utf-8")


def _report_section(
    heading: str,
    summary: pd.DataFrame,
    pairwise: pd.DataFrame,
    result: BenchmarkResult,
    context: dict[str, Any],
    models: list[str],
    primary: str,
    fraction: float,
) -> list[str]:
    """Metric tables, per-class recall, the gold check (full training folds only) and pairwise."""
    lines: list[str] = []
    for metric in HEADLINE_METRICS:
        lines += [f"{heading} {metric}", "", "| set | n features | " + " | ".join(models) + " |"]
        lines.append("|---|---:|" + "---|" * len(models))
        for set_name, columns in result.feature_sets.items():
            cells = " | ".join(_fmt(summary, set_name, m, metric) for m in models)
            lines.append(f"| {set_name} | {len(columns)} | {cells} |")
        lines.append("")
    lines += [f"{heading} Per-class recall ({primary})", "", "| set | " + " | ".join(result.class_names) + " |"]
    lines.append("|---|" + "---:|" * len(result.class_names))
    for set_name in result.feature_sets:
        recalls = []
        for name in result.class_names:
            row = summary[
                (summary.feature_set == set_name) & (summary.model == primary) & (summary.metric == f"recall_{name}")
            ]
            recalls.append(f"{row['mean'].iloc[0]:.3f}" if len(row) else "")
        lines.append(f"| {set_name} | " + " | ".join(recalls) + " |")
    lines.append("")
    if fraction == 1.0 and context.get("gold_training_result"):
        stored = context["gold_training_result"]
        reference = context.get("gold_ungrouped") or {}
        lines += [
            f"{heading} Gold model check",
            "",
            "| | accuracy | balanced accuracy |",
            "|---|---:|---:|",
            f"| stored `training_result` (n={stored.get('n_samples', '?')}, ungrouped CV) | "
            f"{stored.get('accuracy', float('nan')):.3f} | {stored.get('balanced_accuracy', float('nan')):.3f} |",
        ]
        if reference:
            lines.append(
                f"| these labels, gold features, ungrouped 5-fold | {reference['accuracy']:.3f} | "
                f"{reference['balanced_accuracy']:.3f} |"
            )
        lines += [
            f"| these labels, gold features, scene-grouped | {_fmt(summary, 'gold', primary, 'accuracy')} | "
            f"{_fmt(summary, 'gold', primary, 'balanced_accuracy')} |",
            "",
        ]
    if not pairwise.empty:
        lines += [
            f"{heading} Pairwise (a - b)",
            "",
            "Paired per-fold differences [95% CI, corrected resampled t] and that test's p for balanced",
            "accuracy. McNemar tests per-object correctness, so it follows the accuracy difference.",
            "",
            "| model | a | b | accuracy diff | balanced accuracy diff | p (bal. acc.) | McNemar p (repeat 0) | median p |",
            "|---|---|---|---|---|---:|---:|---:|",
        ]
        keys = ["model", "train_fraction_b", "set_a", "set_b"]
        indexed = pairwise.set_index([*keys, "metric"])
        for model, fraction_b, set_a, set_b in pairwise[keys].drop_duplicates().itertuples(index=False):
            acc = indexed.loc[(model, fraction_b, set_a, set_b, "accuracy")]
            bacc = indexed.loc[(model, fraction_b, set_a, set_b, "balanced_accuracy")]
            # A set against its own full-training run names the fraction it is compared with.
            label_b = set_b if fraction_b == fraction else f"{set_b} @ {fraction_b:g}"
            lines.append(
                f"| {model} | {set_a} | {label_b} | {acc.mean_diff:+.3f} [{acc.ci_low:+.3f}, {acc.ci_high:+.3f}] | "
                f"{bacc.mean_diff:+.3f} [{bacc.ci_low:+.3f}, {bacc.ci_high:+.3f}] | {bacc.p_corrected_t:.3g} | "
                f"{acc.mcnemar_p:.3g} | {acc.mcnemar_p_median_over_repeats:.3g} |"
            )
        lines.append("")
    return lines


def run_classifier_benchmark(
    annotations: str | Path | AnnotationManager,
    features: str | Path | pd.DataFrame,
    feature_sets: str | Sequence[str] = ("gpu+cp",),
    model_type: str = "random_forest",
    folds: int = 5,
    repeats: int = 5,
    seed: int = 0,
    extra_tables: Sequence[str | Path | pd.DataFrame] = (),
    merge_classes: str | Mapping[str, str] | None = None,
    out_dir: str | Path = "classifier_benchmark",
    gold_model: str | Path | None = None,
    n_bootstrap: int = 10000,
    train_fractions: str | float | Sequence[str | float] | None = (1.0,),
) -> BenchmarkResult:
    """Score every feature set on identical scene-grouped folds and write the comparison.

    Args:
        annotations: ``AnnotationManager`` JSON (or a loaded manager), keyed
            ``(scene_id, timepoint, object_id)``.
        features: Feature table (CSV/parquet path or frame) with those key columns.
        feature_sets: Set names (see :func:`resolve_feature_sets`), a list or comma-separated text.
        model_type: ``ClassifierTrainer`` model scored for every set, next to the linear probe and kNN.
        folds, repeats, seed: ``repeats`` x ``folds`` scene-grouped folds; repeat ``r`` uses ``seed + r``.
        extra_tables: Tables keyed like ``features`` whose columns are joined on (e.g. embeddings).
        merge_classes: Original -> coarse class mapping, or ``"default"`` for interphase/mitotic/apoptotic.
        out_dir: Receives ``summary.csv``, ``folds.csv``, ``pairwise.csv``, ``predictions.parquet``,
            ``confusion_<set>.png`` and ``report.md``.
        gold_model: Gold classifier pickle. Supplies the ``gold`` set and, when its model type is
            ``model_type``, the hyperparameters.
        n_bootstrap: Bootstrap resamples for the confidence intervals.
        train_fractions: Fractions of each training fold's scenes to train on (see
            :func:`subsample_training_fold`); the test folds never change. Anything but the
            default ``1.0`` adds ``train_fraction`` columns to the tables, one report section and
            one ``confusion_<set>_train<f>.png`` per fraction below 1.
    """
    fractions = parse_train_fractions(train_fractions)
    curve = fractions != [1.0]
    set_names = _as_names(feature_sets)
    if not set_names:
        raise ValueError("No feature sets requested.")
    if folds < 2 or repeats < 1:
        raise ValueError(f"Need folds >= 2 and repeats >= 1; got folds={folds}, repeats={repeats}.")
    merge = parse_merge_classes(merge_classes)
    _require_output_dependencies()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    labels, template_classes = _load_labels(annotations)
    table = _normalize_keys(_read_table(features), "Feature table")
    if table.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"The feature table has duplicate {KEY_COLUMNS} rows; keys must be unique.")
    labelled = labels.merge(table, on=KEY_COLUMNS, how="inner")
    n_unmatched = len(labels) - len(labelled)
    if n_unmatched:
        logger.warning(f"{n_unmatched} of {len(labels)} annotations have no feature row and are not scored")
    if labelled.empty:
        raise ValueError(f"No annotation matches a feature row on {KEY_COLUMNS}.")
    labelled = _join_extra_tables(labelled, extra_tables)

    gold_features: list[str] | None = None
    model_params: dict[str, Any] | None = None
    gold_training_result: dict[str, Any] | None = None
    if gold_model is not None:
        gold_trainer, gold_training_result = _gold_bundle(gold_model)
        gold_features = list(gold_trainer.feature_names)
        if gold_trainer.model_type == model_type:
            model_params = dict(gold_trainer.model_params)

    loader = FeatureLoader(labelled.drop(columns=["label"]))
    sets = resolve_feature_sets(set_names, loader.feature_columns, gold_features)
    used = sorted({c for columns in sets.values() for c in columns})
    data = loader.data[used].astype(float).replace([np.inf, -np.inf], np.nan)

    # Same rows for every set: an object one set cannot describe at all leaves every set.
    keep = np.ones(len(labelled), dtype=bool)
    for columns in sets.values():
        keep &= data[columns].notna().any(axis=1).to_numpy()
    n_dropped = int((~keep).sum())
    if n_dropped:
        logger.warning(f"{n_dropped} labelled objects have no values for some feature set; dropped from every set")
    labelled, data = labelled.loc[keep].reset_index(drop=True), data.loc[keep].reset_index(drop=True)

    label_text = labelled["label"]
    if merge is not None:
        unmapped = sorted(set(label_text) - set(merge))
        if unmapped:
            raise ValueError(f"merge_classes does not map {unmapped}; give every annotated class a coarse class.")
        label_text = label_text.map(merge)
    order = list(dict.fromkeys(merge.values())) if merge else template_classes
    present = set(label_text)
    class_names = [c for c in order if c in present] + sorted(present - set(order))
    y = label_text.map({name: i for i, name in enumerate(class_names)}).to_numpy(dtype=int)
    groups = labelled["scene_id"].to_numpy()

    splits = make_folds(y, groups, folds, repeats, seed)
    # Drawn once from labels and scenes, so every set and model trains on the same subsample.
    subsets = {
        (repeat, fold): subsample_training_fold(
            y, groups, train, fractions, np.random.default_rng([seed, repeat, fold])
        )
        for repeat, fold, train, _ in splits
    }
    smallest = min(int(kept.size) for per_fold in subsets.values() for kept in per_fold.values())
    knn_k = int(_PROBES[KNN][1]["n_neighbors"])
    if smallest < knn_k:
        raise ValueError(
            f"train_fractions {fractions} leave a training subsample of {smallest} labelled objects, fewer than "
            f"the kNN probe's {knn_k} neighbours. Raise the smallest fraction or add labels."
        )
    specs = _model_specs(model_type, model_params)
    models = list(specs)
    fold_rows: list[dict[str, Any]] = []
    prediction_parts: list[pd.DataFrame] = []
    for set_name, columns in sets.items():
        X = data[columns].to_numpy(dtype=float)
        logger.info(f"Benchmarking {set_name} ({len(columns)} features)")
        for repeat, fold, train, test in splits:
            n_scenes_full = int(pd.unique(groups[train]).size)
            for fraction in fractions:
                kept = subsets[(repeat, fold)][fraction]
                n_scenes_kept = int(pd.unique(groups[kept]).size)
                X_train, X_test = _preprocess(X[kept], X[test])
                for model, (kind, params) in specs.items():
                    predicted = _fit_predict(
                        kind, params, seed + repeat, X_train, y[kept], X_test, class_names, columns
                    )
                    fold_rows.append(
                        {
                            "feature_set": set_name,
                            "model": model,
                            "train_fraction": fraction,
                            "repeat": repeat,
                            "fold": fold,
                            "n_train": int(kept.size),
                            "n_train_full": int(train.size),
                            "n_train_scenes": n_scenes_kept,
                            "train_scene_fraction": n_scenes_kept / n_scenes_full,
                            "train_nucleus_fraction": kept.size / train.size,
                            **_fold_metrics(y[test], predicted, class_names),
                        }
                    )
                    part = labelled.loc[test, KEY_COLUMNS].copy()
                    part["feature_set"], part["model"], part["train_fraction"] = set_name, model, fraction
                    part["repeat"], part["fold"] = repeat, fold
                    part["truth"], part["predicted"] = y[test], predicted
                    prediction_parts.append(part)

    folds_df = pd.DataFrame(fold_rows)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    predictions["truth_label"] = [class_names[i] for i in predictions["truth"]]
    predictions["predicted_label"] = [class_names[i] for i in predictions["predicted"]]
    rng = np.random.default_rng(seed)
    metrics = HEADLINE_METRICS + [f"{kind}_{name}" for name in class_names for kind in ("precision", "recall")]
    summary = _summarize(folds_df, metrics, n_bootstrap, rng)
    pairwise = _pairwise(folds_df, predictions, list(sets), fractions, n_bootstrap, rng)

    def written(frame: pd.DataFrame) -> pd.DataFrame:
        # A plain run keeps the tables it wrote before train_fractions existed.
        return frame if curve else frame.drop(columns=[c for c in FRACTION_COLUMNS if c in frame.columns])

    files = [out / "summary.csv", out / "folds.csv", out / "pairwise.csv", out / "predictions.parquet"]
    written(summary).to_csv(files[0], index=False)
    written(folds_df).to_csv(files[1], index=False)
    written(pairwise).to_csv(files[2], index=False)
    written(predictions).to_parquet(files[3], index=False)
    for fraction in fractions:
        at_fraction = predictions[predictions["train_fraction"] == fraction]
        suffix = "" if fraction == 1.0 else f"_train{fraction:g}"
        label = f" (training fraction {fraction:g})" if curve else ""
        for set_name in sets:
            png = out / f"confusion_{_safe_name(set_name)}{suffix}.png"
            _plot_confusions(at_fraction, set_name, models, class_names, png, label)
            files.append(png)

    result = BenchmarkResult(
        out_dir=out,
        summary=summary,
        folds=folds_df,
        pairwise=pairwise,
        predictions=predictions,
        feature_sets=sets,
        class_names=class_names,
        n_objects=len(labelled),
        n_scenes=int(pd.unique(groups).size),
        n_unmatched_annotations=n_unmatched,
        files=files,
    )
    gold_ungrouped = None
    if "gold" in sets and merge is None:
        # A side check for the report; the tables and plots are already written, so a label set
        # too small for its 5 folds must not cost the report.
        try:
            gold_ungrouped = _ungrouped_reference(
                data[sets["gold"]].to_numpy(dtype=float), y, model_type, specs[model_type][1], class_names, seed
            )
        except ValueError as exc:
            logger.warning(f"Ungrouped 5-fold gold reference skipped: {exc}")
    context = {
        "annotations": annotations if not isinstance(annotations, AnnotationManager) else "<AnnotationManager>",
        "features": features if not isinstance(features, pd.DataFrame) else "<DataFrame>",
        "extra_tables": [t if not isinstance(t, pd.DataFrame) else "<DataFrame>" for t in extra_tables],
        "folds": folds,
        "repeats": repeats,
        "seed": seed,
        "merge_classes": merge,
        "model_params": specs[model_type][1],
        "n_dropped": n_dropped,
        "train_fractions": fractions,
        "class_counts": {name: int((y == i).sum()) for i, name in enumerate(class_names)},
        "gold_training_result": gold_training_result if merge is None else None,
        "gold_ungrouped": gold_ungrouped,
    }
    report = out / "report.md"
    _write_report(report, result, context, models, model_type)
    files.append(report)
    logger.info(f"Classifier benchmark written to {out}")
    return result
