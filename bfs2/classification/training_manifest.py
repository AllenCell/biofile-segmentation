"""Assemble one training table from several project roots.

Stage 2 of ``docs/plans/multi-project-training-sets.md``.

A manifest is the list of ``(dataset_id, project_root, features_csv,
annotations_file)`` entries a pooled model was built from. It is saved next to
the model, so "which plates is this model trained on" is answerable later
without reconstructing it from memory.

Two things here are deliberately loud rather than convenient:

* **Feature-column reconciliation.** Projects processed with different
  ``cp_enable_*`` flags produce different columns, and pooling silently
  reduces to the intersection. A silent intersection changes what the model
  sees while looking like success — the same failure mode as importing 12 of
  400 CSV rows — so the dropped columns are reported, not just dropped.
* **Duplicate dataset ids.** Two entries sharing one id defeats the whole
  point of the column: the key stops separating the plates, and
  leave-one-plate-out silently trains and tests on the same batch.

What this module does NOT do is decide whether pooling is *sound*. That is a
measurement, not an opinion — see :mod:`bfs2.classification.cross_validation`.
"""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from bfs2.classification.batch_normalization import BatchStats

logger = logging.getLogger(__name__)

DATASET_COLUMN = "dataset_id"


@dataclass
class TrainingSource:
    """One project contributing to a pooled training set."""

    dataset_id: str
    features_csv: str
    annotations_file: str = ""
    project_root: str = ""

    def __post_init__(self) -> None:
        if not str(self.dataset_id).strip():
            raise ValueError(
                "dataset_id is required and cannot be blank — it is what keeps two "
                "plates' rows apart once they are pooled, and what leave-one-plate-out "
                "splits on. Use the plate barcode or the project-root name."
            )
        self.dataset_id = str(self.dataset_id).strip()


@dataclass
class TrainingManifest:
    """The set of projects a pooled model was built from."""

    sources: list[TrainingSource] = field(default_factory=list)
    notes: str = ""

    def __post_init__(self) -> None:
        seen: dict[str, int] = {}
        for source in self.sources:
            seen[source.dataset_id] = seen.get(source.dataset_id, 0) + 1
        duplicates = sorted(name for name, count in seen.items() if count > 1)
        if duplicates:
            raise ValueError(
                f"Duplicate dataset_id(s) in the manifest: {duplicates}. Each entry needs a "
                "distinct id, or its rows merge with another plate's and leave-one-plate-out "
                "trains and tests on the same batch."
            )

    @property
    def dataset_ids(self) -> list[str]:
        return [source.dataset_id for source in self.sources]

    def to_dict(self) -> dict[str, Any]:
        return {"sources": [asdict(s) for s in self.sources], "notes": self.notes}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingManifest:
        return cls(
            sources=[TrainingSource(**s) for s in data.get("sources", [])],
            notes=data.get("notes", ""),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        logger.info(f"Wrote training manifest with {len(self.sources)} source(s) to {path}")
        return path

    @classmethod
    def load(cls, path: str | Path) -> TrainingManifest:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def reconcile_feature_columns(
    frames: dict[str, pd.DataFrame],
    id_columns: set[str] | None = None,
) -> tuple[list[str], dict[str, list[str]]]:
    """Return ``(shared_feature_columns, dropped_per_dataset)``.

    The shared set is the intersection across every project, because a model
    cannot use a feature that half its training rows lack. ``dropped`` records
    what each project contributed that the others did not, so the caller can
    say *which* projects disagree and about what — a bare count would leave
    the user guessing whether the pooling was even valid.
    """
    if not frames:
        return [], {}

    id_columns = id_columns or set()
    per_dataset = {
        name: {c for c in frame.columns if c not in id_columns and c != DATASET_COLUMN}
        for name, frame in frames.items()
    }
    shared: set[str] = set.intersection(*per_dataset.values()) if per_dataset else set()
    dropped = {name: sorted(cols - shared) for name, cols in per_dataset.items()}
    return sorted(shared), {name: cols for name, cols in dropped.items() if cols}


def assemble_training_table(
    frames: dict[str, pd.DataFrame],
    id_columns: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Concatenate per-project frames into one table tagged by ``dataset_id``.

    ``frames`` maps dataset_id -> that project's feature/annotation table.
    Returns ``(pooled, report)``; the report carries the per-project row
    counts and the reconciliation result, which the caller is expected to
    surface rather than swallow.

    Raises ValueError when the projects share no feature columns at all —
    that is a configuration mismatch, not a small pooling loss, and returning
    an empty feature set would surface much later as an unrelated error.
    """
    if not frames:
        raise ValueError("No projects to assemble; the manifest is empty.")

    shared, dropped = reconcile_feature_columns(frames, id_columns=id_columns)
    if not shared:
        raise ValueError(
            "The projects share no feature columns. They were almost certainly processed "
            "with different feature settings (cp_enable_* flags); pooling them would train "
            "on nothing. Columns per project: "
            + ", ".join(f"{name}={len(frame.columns)}" for name, frame in frames.items())
        )

    keep_ids = sorted((id_columns or set()) & set.union(*(set(f.columns) for f in frames.values())))
    pooled_parts = []
    row_counts: dict[str, int] = {}
    for dataset_id, frame in frames.items():
        columns = [c for c in keep_ids if c in frame.columns] + shared
        part = frame.loc[:, columns].copy()
        # Assigned, never read from the source frame: the manifest is the
        # authority on which project a row came from. A stale dataset_id
        # column carried in from an earlier pooling would silently mislabel
        # provenance, which is the one thing this column has to get right.
        part[DATASET_COLUMN] = dataset_id
        pooled_parts.append(part)
        row_counts[dataset_id] = int(len(part))

    pooled = pd.concat(pooled_parts, ignore_index=True)
    report: dict[str, Any] = {
        "n_datasets": len(frames),
        "n_rows": int(len(pooled)),
        "rows_per_dataset": row_counts,
        "n_shared_features": len(shared),
        "shared_features": shared,
        "dropped_features": dropped,
    }
    if dropped:
        logger.warning(
            "Pooling dropped features not present in every project: "
            + "; ".join(f"{name} lost {len(cols)}" for name, cols in dropped.items())
        )
    logger.info(f"Pooled {report['n_rows']} rows from {len(frames)} project(s) on {len(shared)} shared features")
    return pooled, report


def describe_assembly(report: dict[str, Any]) -> str:
    """One-line human summary of an assembly, for the UI and the log."""
    parts = [
        f"{report['n_rows']} rows from {report['n_datasets']} project(s)",
        f"{report['n_shared_features']} shared features",
    ]
    dropped = report.get("dropped_features") or {}
    if dropped:
        total = sum(len(cols) for cols in dropped.values())
        parts.append(f"{total} column(s) dropped as not shared by all")
    return "; ".join(parts)


# --- Loading real projects -------------------------------------------------
#
# A "source" is a features CSV plus the annotations that label it. Both are
# per-project artifacts; the join is the same (scene_id, object_id, timepoint)
# triple the annotation key uses, with dataset_id supplied by the manifest.

LABEL_COLUMN = "class_label"


def load_source(source: TrainingSource) -> pd.DataFrame:
    """Read one project's features and attach its labels.

    Returns only the labelled rows — an unlabelled cell is not training data —
    tagged with the manifest's ``dataset_id``. The features table is streamed
    and inner-joined to the labels one row block at a time, so only the
    labelled rows are ever held in memory; the result is the one the
    whole-table merge gives (same rows, order, columns and dtypes).

    Raises with the path in the message when a file is missing, because the
    alternative (an empty frame) surfaces much later as "no shared features"
    or "the rarest class has fewer than 2 members", which points nowhere near
    the actual mistake.
    """
    from bfs2.classification.feature_table import FeatureTable

    features_path = Path(source.features_csv)
    if not features_path.exists():
        raise FileNotFoundError(f"Features CSV not found for dataset {source.dataset_id!r}: {features_path}")

    table = FeatureTable.open(features_path)
    columns = table.columns
    if not source.annotations_file:
        raise ValueError(
            f"Dataset {source.dataset_id!r} has no annotations_file; there is nothing to train on. "
            "Point it at the annotations JSON or CSV for that project."
        )

    annotations_path = Path(source.annotations_file)
    if not annotations_path.exists():
        raise FileNotFoundError(f"Annotations not found for dataset {source.dataset_id!r}: {annotations_path}")

    from bfs2.classification.annotation_manager import CellAnnotationManager

    if annotations_path.suffix.lower() == ".csv":
        manager = CellAnnotationManager.load_csv(annotations_path)
    else:
        manager = CellAnnotationManager.load(annotations_path)
    labels = manager.to_dataframe()
    if labels.empty:
        raise ValueError(f"Dataset {source.dataset_id!r}: {annotations_path.name} contains no annotations.")

    id_col = "object_id" if "object_id" in columns else "track_id"
    # Checked before the merge, which would otherwise raise a bare KeyError
    # naming neither the dataset nor the file it came from — and this is the
    # first place a wrong features CSV shows up.
    missing_join = [c for c in (id_col, "timepoint") if c not in columns]
    if missing_join:
        raise ValueError(
            f"Dataset {source.dataset_id!r}: {Path(source.features_csv).name} has no "
            f"{', '.join(repr(c) for c in missing_join)} column, so it cannot be joined to "
            f"{annotations_path.name}. Its columns are {sorted(columns)[:12]}"
            f"{' ...' if len(columns) > 12 else ''}. Is this a features table?"
        )
    join_keys = [id_col, "timepoint"]
    label_keys = ["object_id", "timepoint"]
    # Scene is part of the join whenever both sides have it — without it,
    # object 5 at t=1 in one scene takes another scene's label.
    if "scene_id" in columns and "scene_id" in labels.columns:
        join_keys.append("scene_id")
        label_keys.append("scene_id")

    # An annotations file can itself be pooled (dataset_id populated). Taking
    # every row would let one plate's labels land on another's feature rows —
    # the same cross-plate leak dataset_id exists to prevent, one level up.
    # Blank ids are the single-project case and are all accepted.
    if DATASET_COLUMN in labels.columns:
        tagged = labels[DATASET_COLUMN].fillna("").astype(str).str.strip()
        if tagged.ne("").any():
            matching = tagged == source.dataset_id
            if not matching.any():
                raise ValueError(
                    f"Dataset {source.dataset_id!r}: {annotations_path.name} carries dataset ids "
                    f"{sorted(set(tagged[tagged.ne('')]))} and none of them match. Either the manifest's "
                    "dataset_id is wrong, or this file belongs to a different project."
                )
            dropped = int((~matching).sum())
            if dropped:
                logger.info(f"{source.dataset_id}: ignoring {dropped} annotation(s) belonging to other datasets")
            labels = labels.loc[matching]

    labels = labels.loc[:, [*label_keys, LABEL_COLUMN]].copy()
    _normalize_join_keys(labels, label_keys)
    parts = []
    for block in table.iter_frames():
        _normalize_join_keys(block, join_keys)
        matched = block.merge(labels, left_on=join_keys, right_on=label_keys, how="inner", suffixes=("", "_ann"))
        if len(matched):
            parts.append(matched)
    if not parts:
        raise ValueError(
            f"Dataset {source.dataset_id!r}: none of the {len(labels)} annotations matched a feature row. "
            f"Joined on {join_keys}. The usual cause is a features table built from a different "
            "segmentation run than the one that was annotated."
        )
    merged = pd.concat(parts, ignore_index=True)

    # "unlabeled" is the reserved sentinel for "this cell has no label", not a
    # biological class, and single-project training drops it
    # (FeatureLoader.get_training_data, exclude_unlabeled=True). Pooled training
    # encodes classes as sorted(set(class_label)), so a sentinel row surviving to
    # here becomes a prediction class the model is trained to emit.
    unlabeled = merged[LABEL_COLUMN].astype(str) == "unlabeled"
    n_unlabeled = int(unlabeled.sum())
    if n_unlabeled:
        merged = merged.loc[~unlabeled]
        logger.info(f"{source.dataset_id}: excluded {n_unlabeled} 'unlabeled' row(s) — the sentinel is not a class")
    if merged.empty:
        raise ValueError(
            f"Dataset {source.dataset_id!r}: all {n_unlabeled} matched annotation(s) are 'unlabeled', "
            "which is the sentinel for an un-annotated cell, so there is nothing to train on. "
            "Annotate some cells with a real class, or point this dataset at the annotations file "
            "that has them."
        )

    merged[DATASET_COLUMN] = source.dataset_id
    logger.info(f"{source.dataset_id}: {len(merged)} labelled rows from {table.num_rows} feature rows")
    return merged


def _normalize_join_keys(frame: pd.DataFrame, keys: list[str]) -> None:
    """Scene ids as strings, numeric keys as numbers, so both sides of the join compare alike."""
    for key in keys:
        if key in ("scene_id",):
            frame[key] = frame[key].fillna("").astype(str)
        else:
            frame[key] = pd.to_numeric(frame[key], errors="coerce")


def load_manifest_frames(manifest: TrainingManifest) -> dict[str, pd.DataFrame]:
    """Load every source in a manifest. Keyed by dataset_id."""
    return {source.dataset_id: load_source(source) for source in manifest.sources}


def population_batch_stats(manifest: TrainingManifest, feature_columns: Sequence[str]) -> dict[str, BatchStats]:
    """Per-batch statistics of every feature row of every source, keyed by ``dataset_id``.

    This is the population per-batch statistics are estimated from.
    :func:`load_source` returns only the rows an annotator happened to label,
    and a median over those is not the median of the plate that
    ``BatchClassifier`` normalises against when it predicts — so a model whose
    statistics came from the labelled subset is asked to predict in
    coordinates it was never trained in.

    Each source's ``feature_columns`` are streamed from its features table and
    reduced to median and MAD exactly (``stream_batch_stats``), so no plate is
    ever held in memory; pass the result to ``normalize_per_batch`` as
    ``population_stats``.
    """
    from bfs2.classification.batch_normalization import stream_batch_stats
    from bfs2.classification.feature_table import FeatureTable

    columns = list(feature_columns)
    stats: dict[str, BatchStats] = {}
    for source in manifest.sources:
        path = Path(source.features_csv)
        if not path.exists():
            raise FileNotFoundError(f"Features CSV not found for dataset {source.dataset_id!r}: {path}")
        table = FeatureTable.open(path)
        available = set(table.columns)
        missing = [c for c in columns if c not in available]
        if missing:
            raise ValueError(
                f"Dataset {source.dataset_id!r}: {path.name} has no {missing[:5]} column(s), so its "
                "per-batch statistics cannot be estimated from the same population a prediction run "
                "uses. Pool projects built from one feature configuration, or train with "
                "batch_normalize=False."
            )
        [(_, source_stats)] = stream_batch_stats(
            functools.partial(table.iter_frames, columns), columns, dataset_id=source.dataset_id
        )
        stats[source.dataset_id] = source_stats
    logger.info(
        f"Read {sum(s.n_rows for s in stats.values())} feature row(s) from {len(manifest.sources)} project(s) "
        "as the per-batch statistics population"
    )
    return stats


def check_prerequisites(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """The §5 checks, run against the loaded tables rather than assumed.

    Returns ``{"ok": bool, "problems": [...], "warnings": [...], ...}``.

    * **Scene-id overlap** is the one that corrupts data rather than merely
      degrading a model — but only for projects that predate ``dataset_id``.
      With provenance in the key it is downgraded to a warning, because the
      rows stay separable; it still matters, since a shared scene id usually
      means the two "projects" are the same plate twice.
    * **Feature-column disagreement** means different ``cp_enable_*`` flags.
      Pooling then silently reduces to the intersection.
    * **A single dataset** is not an error, but leave-one-plate-out cannot
      run, so the whole exercise has no way to check itself.
    """
    problems: list[str] = []
    warnings: list[str] = []

    if len(frames) < 2:
        warnings.append(
            f"Only {len(frames)} dataset(s). Pooling needs two or more, and leave-one-plate-out "
            "cannot run at all below two — there is no way to check whether the model travels."
        )

    scenes = {name: set(frame["scene_id"].astype(str)) for name, frame in frames.items() if "scene_id" in frame.columns}
    names = sorted(scenes)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            shared = scenes[left] & scenes[right]
            if shared:
                sample = sorted(shared)[:3]
                warnings.append(
                    f"{left} and {right} share {len(shared)} scene id(s) (e.g. {sample}). "
                    "dataset_id keeps their rows apart, but identical scene ids usually mean the "
                    "same plate was added twice — check before trusting the pooled counts."
                )

    _, dropped = reconcile_feature_columns(frames)
    if dropped:
        detail = "; ".join(f"{name} has {len(cols)} the others lack" for name, cols in dropped.items())
        problems.append(
            f"The projects disagree on feature columns ({detail}). They were processed with different "
            "feature settings; pooling silently reduces to the intersection, which is a confound no "
            "amount of normalisation removes."
        )

    return {
        "ok": not problems,
        "problems": problems,
        "warnings": warnings,
        "n_datasets": len(frames),
        "rows_per_dataset": {name: int(len(frame)) for name, frame in frames.items()},
    }
