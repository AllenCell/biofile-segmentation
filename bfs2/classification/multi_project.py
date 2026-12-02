"""One entry point for pooled, multi-project classifier training.

Stages 1-4 of ``docs/plans/multi-project-training-sets.md``, composed in the
order the plan prescribes:

    prerequisites -> assemble -> MEASURE -> (normalise) -> train -> validate

The measurement comes before the normalisation, deliberately. §4 is explicit
that leave-one-plate-out versus random-split is what decides whether per-batch
normalisation needs to exist for a given set of plates, and building the
correction first would mean never finding out. ``batch_normalize="auto"``
encodes that: it runs the measurement and enables the correction only if the
gap justifies it, recording both the decision and the number behind it.

The CLI and the Streamlit page both call :func:`run_multi_project_training`,
so there is one implementation of "what pooling means" rather than two that
can drift.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from bfs2.classification.batch_normalization import MIN_ROWS_FOR_BATCH_STATS, normalize_per_batch
from bfs2.classification.cross_validation import (
    batch_effect_report,
    feature_group_comparison,
    leave_one_batch_out,
)
from bfs2.classification.training_manifest import (
    DATASET_COLUMN,
    LABEL_COLUMN,
    TrainingManifest,
    assemble_training_table,
    check_prerequisites,
    describe_assembly,
    load_manifest_frames,
    population_batch_stats,
)

logger = logging.getLogger(__name__)

# Accuracy the pooled model loses when a whole plate is held out, above which
# `batch_normalize="auto"` turns the correction on.
#
# This is a default, not a fact — §4 deliberately fixes no threshold, because
# what counts as material depends on how the model is used. It is exposed as a
# parameter and the measured gap is always reported, so the number behind the
# decision is visible rather than implied.
DEFAULT_BATCH_EFFECT_THRESHOLD = 0.05

# Columns that identify a row rather than describe it. Kept out of the feature
# set but carried through the pooled table.
ID_COLUMNS = {
    "object_id",
    "track_id",
    "label_id",
    "timepoint",
    "scene_id",
    "position",
    DATASET_COLUMN,
    LABEL_COLUMN,
    "class_id",
    "confidence",
    "source",
    "centroid_z",
    "centroid_y",
    "centroid_x",
}


_TRUTHY = {"true", "yes", "on", "1"}
_FALSY = {"false", "no", "off", "0", ""}


def _coerce_batch_normalize(value: str | bool) -> bool:
    """Interpret an explicit batch_normalize setting.

    Written out rather than using ``bool()`` because ``bool("off")`` is True:
    every non-empty string enabled normalisation, so a config or CLI passing
    "false" silently turned it on.
    """
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    raise ValueError(f"batch_normalize must be 'auto', a bool, or one of {sorted(_TRUTHY | _FALSY)}; got {value!r}")


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    """Numeric columns that are not identifiers or plate metadata (``Metadata_*``)."""
    return [
        c
        for c in frame.columns
        if c not in ID_COLUMNS
        and not c.endswith("_ann")
        and not c.startswith("Metadata_")
        and pd.api.types.is_numeric_dtype(frame[c])
    ]


def run_multi_project_training(
    manifest: TrainingManifest,
    model_factory=None,
    model_type: str = "random_forest",
    model_params: dict[str, Any] | None = None,
    batch_normalize: str | bool = "auto",
    batch_effect_threshold: float = DEFAULT_BATCH_EFFECT_THRESHOLD,
    cv_folds: int = 5,
    measure: bool = True,
) -> dict[str, Any]:
    """Pool the manifest's projects and train one classifier over them.

    ``batch_normalize`` is ``"auto"`` (measure, then decide), True (force on)
    or False (force off).

    Returns a dict carrying the trained model, the pooled table, and every
    intermediate report — prerequisites, assembly, the batch-effect
    measurement, and the final leave-one-plate-out validation. Callers are
    expected to show these; they are the evidence that the pooling was sound,
    and a pooled model without them is just a model with more rows.

    Does NOT save anything. The caller owns where a model goes, and silently
    writing into a project root from a library function is how artifacts end
    up somewhere nobody looks.
    """
    from bfs2.classification.classifier_trainer import ClassifierTrainer

    if model_factory is None:

        def _default_factory():
            return ClassifierTrainer(model_type=model_type, model_params=model_params)._create_model()

        model_factory = _default_factory

    frames = load_manifest_frames(manifest)
    prerequisites = check_prerequisites(frames)
    for problem in prerequisites["problems"]:
        logger.warning(f"Prerequisite: {problem}")
    for warning in prerequisites["warnings"]:
        logger.warning(f"Prerequisite: {warning}")

    pooled, assembly = assemble_training_table(frames, id_columns=ID_COLUMNS)
    logger.info(describe_assembly(assembly))

    features = _feature_columns(pooled)
    if not features:
        raise ValueError(
            "No numeric feature columns survived pooling. Check that the projects' features CSVs "
            "come from the same feature configuration."
        )

    labelled = pooled.dropna(subset=[LABEL_COLUMN])
    if labelled.empty:
        raise ValueError(f"No labelled rows after pooling; every {LABEL_COLUMN!r} value is missing.")

    X = labelled.loc[:, features].fillna(0.0).to_numpy(dtype=float)
    batches = labelled[DATASET_COLUMN].astype(str).to_numpy()

    # Integer class ids, in sorted-name order — the same contract
    # FeatureLoader.get_training_data produces for single-project training, and
    # the one the prediction path requires.
    #
    # Fitting on the raw strings trains and saves without complaint, and then
    # BatchClassifier.predict does `int(p)` on every prediction (to map ids
    # through the model's own classes_), so a string-fitted model raises
    # `invalid literal for int()` at the first predict. A pooled model that
    # cannot predict is not a pooled model.
    class_names = sorted(set(labelled[LABEL_COLUMN].astype(str)))
    label_to_id = {name: index for index, name in enumerate(class_names)}
    y = labelled[LABEL_COLUMN].astype(str).map(label_to_id).to_numpy(dtype=int)

    # MEASURE FIRST. This is the order §4 argues for: the gap is what says
    # whether the correction below needs to exist at all.
    effect: dict[str, Any] | None = None
    if measure or batch_normalize == "auto":
        try:
            effect = batch_effect_report(X, y, batches, model_factory, cv_folds=cv_folds)
            # The gap is baseline minus the POOLED leave-one-plate-out score,
            # so that is the number to print beside it — printing the plate
            # mean here left three numbers that do not subtract.
            logger.info(
                f"Batch effect: random-split {effect['random_split']['accuracy']:.3f} vs "
                f"pooled leave-one-plate-out {effect['leave_one_plate_out']['pooled_accuracy']:.3f} "
                f"(gap {effect['accuracy_gap']:.3f}; "
                f"plate mean {effect['leave_one_plate_out']['mean_accuracy']:.3f})"
            )
        except ValueError as exc:
            # One dataset, or a class too rare to stratify. Not fatal — the
            # pooled model is still trainable — but the check that would have
            # validated it cannot run, and that must be visible.
            logger.warning(f"Could not measure the batch effect: {exc}")
            effect = {"error": str(exc)}

    # Which features fail to travel — the cheapest fix for a batch effect is
    # often dropping a feature group, not correcting for it.
    groups: dict[str, Any] | None = None
    if effect and "error" not in effect:
        try:
            # NaN-filled to match X, which is what the model is actually
            # trained on. Passing the raw frame meant the diagnostic ran on
            # different data than training and simply failed whenever the pooled
            # table had gaps — reported as "could not compare feature groups"
            # rather than as the mismatch it was. A frame, not X: the groups are
            # column names and have to be selectable by name.
            groups = feature_group_comparison(
                labelled.loc[:, features].fillna(0.0), y, batches, model_factory, split_feature_groups(features)
            )
        except Exception as exc:  # noqa: BLE001 - a diagnostic must not fail the run
            logger.warning(f"Could not compare feature groups: {exc}")
            groups = {"error": str(exc)}

    if batch_normalize == "auto":
        gap = effect.get("accuracy_gap") if effect and "error" not in effect else None
        normalize = gap is not None and gap > batch_effect_threshold
        decision = (
            f"gap {gap:.3f} > {batch_effect_threshold} — enabling per-batch normalisation"
            if normalize
            else f"gap {gap:.3f} <= {batch_effect_threshold} — features already travel, leaving it off"
            if gap is not None
            else "batch effect could not be measured — leaving normalisation off rather than guessing"
        )
        logger.info(f"batch_normalize=auto: {decision}")
    else:
        # bool("off") is True — every non-empty string enabled normalisation,
        # so passing "false" from a config or a CLI turned it ON. Parse the
        # strings, and refuse anything unrecognised rather than guessing.
        normalize = _coerce_batch_normalize(batch_normalize)
        decision = f"batch_normalize={batch_normalize!r} -> {'on' if normalize else 'off'} (explicit)"

    normalization_report: dict[str, Any] | None = None
    if normalize:
        # The statistics come from every feature row of each plate, not from
        # the labelled ones being transformed: BatchClassifier normalises the
        # whole plate it is handed, so a median taken over whichever cells an
        # annotator happened to label puts training and prediction in
        # different coordinates for the same cell — silently, since both
        # halves succeed.
        population_stats = population_batch_stats(manifest, features)
        labelled, _, normalization_report = normalize_per_batch(
            labelled, features, batch_column=DATASET_COLUMN, population_stats=population_stats
        )
        left_raw = normalization_report["batches_left_alone"]
        if left_raw:
            raise ValueError(
                f"Per-batch normalisation left {sorted(left_raw)} raw: fewer than "
                f"{MIN_ROWS_FOR_BATCH_STATS} feature rows to estimate a median and MAD from "
                f"({left_raw}). Training on those rows would mark the model normalised while part "
                "of it is not, and prediction normalises every plate it is given. Drop those "
                "project(s) from the manifest, or train with batch_normalize=False."
            )
        X = labelled.loc[:, features].fillna(0.0).to_numpy(dtype=float)

    # Fit a real ClassifierTrainer, not a bare estimator. The prediction path
    # is BatchClassifier.from_model_file -> ClassifierTrainer.load, so a bundle
    # holding only {model, feature_columns} loads as nothing usable — a pooled
    # model that cannot be used to predict is not a feature.
    trainer = ClassifierTrainer(model_type=model_type, model_params=model_params)
    # class_names in id order, so class_names[i] is the name of class id i —
    # which is what _build_class_id_to_name pairs against model.classes_.
    trainer.fit(X, y, class_names=class_names, feature_names=features, compute_cv=False)
    trainer.batch_normalized = normalize
    trainer.training_manifest = manifest.to_dict()
    model = trainer.model

    # Validate what was actually built, after any normalisation, so the
    # reported score describes the model the caller receives.
    try:
        # class_names labels the confusion matrix; without it the report is a
        # matrix of integer ids now that y is encoded.
        validation = leave_one_batch_out(X, y, batches, model_factory, class_names=class_names)
    except ValueError as exc:
        validation = {"error": str(exc)}

    return {
        "trainer": trainer,
        "model": model,
        "feature_columns": features,
        # The names, not the encoded ids the model was fitted on — this is
        # what summarize_run prints and what a caller reads back.
        "class_names": class_names,
        "pooled": labelled,
        "n_rows": int(len(labelled)),
        "batch_normalized": normalize,
        "batch_normalize_decision": decision,
        "prerequisites": prerequisites,
        "assembly": assembly,
        "batch_effect": effect,
        "feature_groups": groups,
        "normalization": normalization_report,
        "validation": validation,
        "manifest": manifest.to_dict(),
    }


def summarize_run(result: dict[str, Any]) -> list[str]:
    """Human-readable lines describing a pooled run, for a CLI or the UI."""
    lines = [
        f"Pooled {result['n_rows']} labelled rows from {result['assembly']['n_datasets']} project(s)",
        f"  {describe_assembly(result['assembly'])}",
        f"  classes: {', '.join(result['class_names'])}",
    ]
    effect = result.get("batch_effect") or {}
    if "error" in effect:
        lines.append(f"  batch effect: NOT MEASURED — {effect['error']}")
    elif effect:
        lines.append(
            f"  random-split accuracy {effect['random_split']['accuracy']:.3f} vs "
            f"pooled leave-one-plate-out {effect['leave_one_plate_out']['pooled_accuracy']:.3f} "
            f"(gap {effect['accuracy_gap']:.3f}; "
            f"plate mean {effect['leave_one_plate_out']['mean_accuracy']:.3f})"
        )
    lines.append(f"  {result['batch_normalize_decision']}")

    validation = result.get("validation") or {}
    if "error" in validation:
        lines.append(f"  leave-one-plate-out: NOT RUN — {validation['error']}")
    else:
        lines.append(
            f"  leave-one-plate-out: {validation['mean_accuracy']:.3f} "
            f"± {validation['std_accuracy']:.3f} over {validation['n_batches_scored']} plate(s)"
        )
        for name, scores in sorted(validation.get("per_batch", {}).items()):
            lines.append(f"    {name}: {scores['accuracy']:.3f} ({scores['n_test']} rows held out)")

    groups = result.get("feature_groups") or {}
    if groups and "error" not in groups:
        lines.append("  by feature group (leave-one-plate-out):")
        for name, scores in sorted(groups.items()):
            if "error" in scores:
                lines.append(f"    {name}: {scores['error']}")
            else:
                lines.append(
                    f"    {name}: {scores['mean_accuracy']:.3f} "
                    f"(mean over {scores['n_batches_scored']} held-out plate(s))"
                )

    for problem in result["prerequisites"]["problems"]:
        lines.append(f"  PROBLEM: {problem}")
    for warning in result["prerequisites"]["warnings"]:
        lines.append(f"  warning: {warning}")
    return lines


# Column-name fragments that mark a feature as intensity/texture rather than
# shape. §3 of the plan predicts these are the ones that do not travel between
# plates — they move with staining batch, exposure, photobleaching and cell
# density, none of which "same microscope settings" constrains. Splitting the
# groups turns that prediction into a measurement.
INTENSITY_MARKERS = ("int_", "intensity", "texture", "glcm", "granularity", "radial", "correlation")


def split_feature_groups(columns) -> dict[str, list[str]]:
    """Partition feature columns into shape vs intensity/texture.

    Name-based, so it is a heuristic and not a guarantee — a feature the
    markers miss lands in "morphology" and would make that group look worse
    than it is. Reported groups always list their columns so the split can be
    checked rather than trusted.
    """
    intensity: list[str] = []
    morphology: list[str] = []
    for column in columns:
        lowered = str(column).lower()
        (intensity if any(m in lowered for m in INTENSITY_MARKERS) else morphology).append(column)
    groups: dict[str, list[str]] = {}
    if morphology:
        groups["morphology"] = morphology
    if intensity:
        groups["intensity_texture"] = intensity
    return groups


def discover_poolable_projects(search_dir: str | Path) -> list[Path]:
    """Subdirectories of ``search_dir`` that look like poolable BFS projects.

    "Looks like" means it holds both a features CSV and an annotations file —
    the two things :func:`load_source` needs. Listing every subdirectory and
    failing later at load time would put the error a long way from the choice
    that caused it.

    Sorted by name so the picker order is stable between sessions.
    """
    search = Path(search_dir)
    if not search.is_dir():
        return []
    found = []
    for child in sorted(search.iterdir()):
        if not child.is_dir():
            continue
        has_features = any((child / "features").glob("*.csv"))
        has_annotations = any((child / "annotations").glob("*.json")) or any((child / "annotations").glob("*.csv"))
        if has_features and has_annotations:
            found.append(child)
    return found


def manifest_from_projects(
    project_roots: Sequence[str | Path],
    features_name: str = "features.csv",
    annotations_name: str = "",
) -> TrainingManifest:
    """Build a manifest by discovering artifacts under each project root.

    ``dataset_id`` defaults to the project directory name, which is the
    barcode in this codebase's layout. Discovery is best-effort and reports
    what it could not find, rather than producing a manifest with blank
    entries that fail later at load time.
    """
    from bfs2.classification.training_manifest import TrainingSource

    sources = []
    problems = []
    for root in project_roots:
        root_path = Path(root)
        dataset_id = root_path.name
        features = root_path / "features" / features_name
        if not features.exists():
            candidates = sorted(root_path.glob("features/*.csv"))
            features = candidates[0] if candidates else features
        annotations = ""
        if annotations_name:
            annotations = str(root_path / "annotations" / annotations_name)
        else:
            # Both formats. load_source reads .csv through
            # CellAnnotationManager.load_csv and discover_poolable_projects
            # accepts a project on either — so globbing only .json meant a
            # CSV-only project passed discovery, appeared in the pool list, and
            # then contributed nothing, reported as having no annotations.
            found = sorted(
                [*root_path.glob("annotations/*.json"), *root_path.glob("annotations/*.csv")],
                key=lambda p: p.stat().st_mtime if p.exists() else 0,
                reverse=True,
            )
            annotations = str(found[0]) if found else ""

        if not features.exists():
            problems.append(f"{dataset_id}: no features CSV under {root_path / 'features'}")
            continue
        if not annotations:
            problems.append(f"{dataset_id}: no annotations file under {root_path / 'annotations'}")
            continue
        sources.append(
            TrainingSource(
                dataset_id=dataset_id,
                features_csv=str(features),
                annotations_file=annotations,
                project_root=str(root_path),
            )
        )

    if problems:
        logger.warning("Skipped project(s) while building the manifest: " + "; ".join(problems))
    if not sources:
        raise ValueError(
            "No usable projects found. Each root needs a features CSV and an annotations file. "
            + ("Problems: " + "; ".join(problems) if problems else "")
        )
    return TrainingManifest(sources=sources)
