"""Profiling stage: object features -> well profiles -> batch correction -> retrieval metrics -> 2-D maps.

The algorithms are DeepCellMorpho's (``bfs2.profiling.backend``); this module adapts them to a BFS
feature table, whose feature columns are chosen by family prefix (``cp_``, ``gpu_``, ``emb_``) and
whose plate columns (``Metadata_Plate``, ``Metadata_Well``, ...) come from the plate join.

Order of operations, as in Abdelmoula et al. (Nature Methods 2026, Methods):

1. Aggregate objects -> sites (``scene_id``) -> wells with the median (or mean), so every site
   weighs the same in its well whatever its cell count.
2. Correct. SSL embeddings (only ``emb_*`` columns): sphering fit on the control wells -> per-plate
   robust MAD -> Harmony over batches. Any hand-crafted column (``cp_*``, ``gpu_*``) switches to the
   CellProfiler recipe: per-plate MAD -> pycytominer feature selection (hand-crafted columns only)
   -> sphering -> Harmony. Each step runs only when listed in ``corrections``; a listed step that
   cannot run raises, it is never skipped.
3. Retrieval (PNSB, PNSBW, NSCB) on the corrected profiles with the control wells removed: they
   are the sphering reference, not perturbations to retrieve.
4. UMAP / t-SNE coordinates of the corrected profiles.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..io.plate_metadata import _ID_COLUMNS as ID_COLUMNS
from ..io.plate_metadata import METADATA_PREFIX
from ..types.requests import ProfilingRequest
from ..types.results import ProfilingResult
from . import backend

logger = logging.getLogger(__name__)

PLATE_COL = "Metadata_Plate"
WELL_COL = "Metadata_Well"
SITE_COL = "scene_id"
FAMILY_PREFIXES = {"cp": "cp_", "gpu": "gpu_", "emb": "emb_"}
EMBEDDING_PREFIX = "emb_"
# Where an object sits in its image (BFS gpu_centroid_*/gpu_bbox_*, CellProfiler Location_*,
# AreaShape_Center_*, BoundingBoxMinimum/Maximum_*): not phenotype, and it varies by site.
# BoundingBoxArea is a size, so it is NOT matched.
POSITION_COLUMN = re.compile(r"centroid|bbox|location_|center_[xyz]|boundingbox(minimum|maximum)", re.IGNORECASE)
# The perturbation key built from ``perturbation_columns``; PNSB/PNSBW group on it.
PERTURBATION_COL = "Metadata_perturbation"
PROFILING_DIRNAME = "profiling"
MANIFEST_NAME = "profiling_manifest.json"
_DEPENDENCIES = ("copairs", "pycytominer", "harmonypy", "umap-learn", "deepcellmorpho")


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


def _is_feature_dtype(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def select_feature_columns(table: pd.DataFrame, families: Sequence[str]) -> list[str]:
    """Numeric columns of ``families`` (``"all"`` = cp, gpu and emb), without object-position columns."""
    numeric = [
        c
        for c in table.columns
        if c not in ID_COLUMNS and not str(c).startswith(METADATA_PREFIX) and _is_feature_dtype(table[c])
    ]
    if "all" in families:
        families = list(FAMILY_PREFIXES)
    unknown = sorted(set(families) - set(FAMILY_PREFIXES))
    if unknown:
        raise ValueError(f"Unknown feature families {unknown}; use 'all' or any of {sorted(FAMILY_PREFIXES)}")
    prefixes = tuple(FAMILY_PREFIXES[f] for f in families)
    cols = [c for c in numeric if str(c).startswith(prefixes) and not POSITION_COLUMN.search(str(c))]
    if not cols:
        present = sorted({str(c).split("_", 1)[0] + "_" for c in numeric})
        raise ValueError(
            f"No feature columns for families {list(families)}. Numeric columns in the table start with "
            f"{present or 'nothing'}; pick prof_feature_families from cp, gpu, emb or 'all'."
        )
    return cols


def load_feature_table(path: Path, families: Sequence[str]) -> tuple[pd.DataFrame, list[str]]:
    """Read the id, ``Metadata_*`` and selected feature columns of a BFS feature table."""
    if not path.exists():
        raise FileNotFoundError(
            f"Feature table {path} does not exist. Run the features stage first, or set prof_feature_table."
        )
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        schema_file = next(path.glob("*.parquet"), path) if path.is_dir() else path
        empty = pq.read_schema(schema_file).empty_table().to_pandas()
        features = select_feature_columns(empty, families)
        keep = [c for c in empty.columns if c in ID_COLUMNS or str(c).startswith(METADATA_PREFIX)]
        table = pd.read_parquet(path, columns=keep + features)
    elif path.suffix == ".csv":
        from ..io.plate_metadata import metadata_csv_dtypes

        table = pd.read_csv(path, dtype=metadata_csv_dtypes(path))
        features = select_feature_columns(table, families)
    else:
        raise ValueError(f"Feature table must be .parquet or .csv, got {path.name}")
    missing = [c for c in (PLATE_COL, WELL_COL) if c not in table.columns]
    if missing:
        raise KeyError(
            f"{path.name} has no {missing} column(s). Profiling groups wells by plate; attach the plate "
            "metadata in the features stage (feat_plate_metadata_csv) first."
        )
    return table, features


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _group(table: pd.DataFrame, keys: list[str], features: list[str], statistic: str) -> pd.DataFrame:
    """One row per ``keys``: ``statistic`` of each feature, plus every ``Metadata_*`` column that is
    constant within every group (a column that varies inside a group, like ``Metadata_Site`` within a
    well, describes no single profile and is dropped)."""
    grouped = table.groupby(keys, sort=True, dropna=True, observed=True)
    values = grouped[features].agg(statistic)
    meta = [c for c in table.columns if str(c).startswith(METADATA_PREFIX) and c not in keys]
    if meta:
        constant = grouped[meta].nunique(dropna=False).le(1).all()
        meta = [c for c in meta if constant[c]]
    parts = [grouped[meta].first()] if meta else []
    if "n_objects" in table.columns:  # sites -> wells
        parts += [grouped["n_objects"].sum(), grouped.size().rename("n_sites")]
    else:
        parts.append(grouped.size().rename("n_objects"))
    parts.append(values)
    return pd.concat(parts, axis=1).reset_index()


def aggregate_profiles(table: pd.DataFrame, features: list[str], level: str, statistic: str) -> pd.DataFrame:
    """Objects -> sites -> wells (``level="well"``) or objects -> sites (``level="site"``)."""
    unplated = table[PLATE_COL].isna() | table[WELL_COL].isna()
    if unplated.any():
        logger.warning("Profiling drops %d of %d rows with no plate or well", int(unplated.sum()), len(table))
        table = table[~unplated]
    if SITE_COL in table.columns:
        site_keys = [PLATE_COL, WELL_COL, SITE_COL]
    elif "Metadata_Site" in table.columns:
        site_keys = [PLATE_COL, WELL_COL, "Metadata_Site"]
    else:
        site_keys = [PLATE_COL, WELL_COL]
    sites = _group(table, site_keys, features, statistic)
    if level == "site":
        return sites
    site_only = [c for c in site_keys if c not in (PLATE_COL, WELL_COL)]
    return _group(sites.drop(columns=site_only), [PLATE_COL, WELL_COL], features, statistic)


def drop_incomplete_features(profiles: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str]]:
    """Split ``features`` into those finite in every profile and those that are not."""
    values = profiles[features].to_numpy(dtype=np.float64)
    finite = np.isfinite(values).all(axis=0)
    kept = [c for c, ok in zip(features, finite, strict=True) if ok]
    dropped = [c for c, ok in zip(features, finite, strict=True) if not ok]
    if not kept:
        raise ValueError(f"Every one of the {len(features)} feature columns is missing in at least one profile")
    return kept, dropped


# ---------------------------------------------------------------------------
# Correction
# ---------------------------------------------------------------------------


def control_mask(profiles: pd.DataFrame, column: str, label: str) -> np.ndarray:
    if column not in profiles.columns:
        raise KeyError(f"Control column {column!r} is not in the profiles; set prof_control_column")
    return (profiles[column].astype("string") == label).fillna(False).to_numpy(dtype=bool)


def _missing_dependency(step: str, exc: ImportError) -> ImportError:
    extra = "harmony" if step == "harmony" else "profiling"
    note = " (harmonypy is GPL-3.0, so it is not part of the default install)" if step == "harmony" else ""
    return ImportError(f"Profiling step {step!r} needs {exc.name}{note}: pip install 'bfs2[{extra}]'")


def correct_profiles(
    profiles: pd.DataFrame,
    features: list[str],
    request: ProfilingRequest,
    controls: np.ndarray,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Run the listed correction steps in the paper's order; returns (profiles, features, steps run)."""
    pp = backend.postprocess
    defaults = pp.PostprocessConfig()
    steps = set(request.corrections)
    handcrafted = [c for c in features if not c.startswith(EMBEDDING_PREFIX)]
    ran: list[str] = []

    def run(step: str, fn: Any) -> Any:
        try:
            out = fn()
        except ImportError as exc:
            raise _missing_dependency(step, exc) from exc
        except ValueError as exc:
            fix = (
                "Set prof_feature_selection to False"
                if step == "feature_selection"
                else "Remove it from prof_corrections"
            )
            raise ValueError(f"Profiling step {step!r} failed: {exc}. {fix}.") from exc
        ran.append(step)
        logger.info("Profiling: %s done", step)
        return out

    def sphere(table: pd.DataFrame) -> pd.DataFrame:
        if not controls.any():
            raise ValueError(
                f"no profile has {request.control_column} == {request.control_label!r} to fit the sphering on"
            )
        return pp.spherize(table, table[controls], features, defaults.sphering_method, defaults.sphering_epsilon)

    out = profiles
    if handcrafted:
        if "mad" in steps:
            out = run("mad", lambda: pp.robust_mad(out, features, PLATE_COL))
        if request.feature_selection:
            kept = set(run("feature_selection", lambda: pp.select_features(out, handcrafted)))
            dropped = [c for c in handcrafted if c not in kept]
            features = [c for c in features if c not in dropped]
            out = out.drop(columns=dropped)
            logger.info("Profiling: feature selection kept %d of %d hand-crafted features", len(kept), len(handcrafted))
        if "sphering" in steps:
            out = run("sphering", lambda: sphere(out))
    else:
        if "sphering" in steps:
            out = run("sphering", lambda: sphere(out))
        if "mad" in steps:
            out = run("mad", lambda: pp.robust_mad(out, features, PLATE_COL))
    if "harmony" in steps:
        batch = request.batch_column
        if batch not in out.columns:
            raise KeyError(f"Batch column {batch!r} is not in the profiles; set prof_batch_column")
        # harmonypy one-hot encodes the batch column; the plate join's "string" dtype encodes to
        # nullable booleans that harmonypy's numpy maths cannot take, so hand it plain objects.
        dtype = out[batch].dtype
        out = run("harmony", lambda: pp.harmony(out.astype({batch: object}), features, batch, request.seed)).astype(
            {batch: dtype}
        )
    return out, features, ran


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------


def perturbation_key(
    profiles: pd.DataFrame, columns: Sequence[str], controls: np.ndarray, control_label: str
) -> pd.Series:
    """The first non-empty value of ``columns`` per profile; control profiles get ``control_label``.

    Coalescing lets one key cover tables whose compounds are named in different columns, e.g. source 6
    library compounds by ``compoundNumber`` and Target-2 compounds by ``broad_sample``.
    """
    key = pd.Series(pd.NA, index=profiles.index, dtype="string")
    for column in columns:
        if column not in profiles.columns:
            raise KeyError(f"Perturbation column {column!r} is not in the profiles; set prof_perturbation_column")
        values = profiles[column].astype("string").str.strip()
        key = key.mask(key.isna() & values.ne("").fillna(False), values)
    key[controls] = control_label
    return key.astype(object).where(key.notna(), None)


def run_task(table: pd.DataFrame, task: Any, features: list[str], settings: Any) -> Any:
    """DeepCellMorpho's ``retrieval.run_task`` with the feature columns given rather than found by name."""
    r = backend.retrieval
    table = table.dropna(subset=task.columns)
    if task.aggregate_by is not None:
        table = r.aggregate_profiles(table, task.aggregate_by, features, settings.aggregation)
    table = table.reset_index(drop=True)
    is_query = ~table[task.group_col].isin(settings.exclude_queries).to_numpy()
    queries = np.flatnonzero(is_query) if settings.engine == "dense" else None
    ap = r.average_precision(table, table[features].to_numpy(), task, settings.engine, queries)
    ap = ap[~ap[task.group_col].isin(settings.exclude_queries)]
    ap = ap[ap["n_pos_pairs"] > 0].reset_index(drop=True)
    if ap.empty:
        raise ValueError(f"{task.name}: no query profile has a positive pair")
    maps = r.mean_average_precision(ap, task.group_col, settings)
    return r.RetrievalResult(task=task, profiles=table.drop(columns=features), ap=ap, map=maps)


def build_tasks(request: ProfilingRequest) -> dict[str, Any]:
    r = backend.retrieval
    builders = {
        "PNSB": lambda: r.pnsb_task(compound_col=PERTURBATION_COL, batch_col=request.batch_column),
        "PNSBW": lambda: r.pnsbw_task(compound_col=PERTURBATION_COL, batch_col=request.batch_column, well_col=WELL_COL),
        "NSCB": lambda: r.nscb_task(
            target_col=request.annotation_column, compound_col=PERTURBATION_COL, batch_col=request.batch_column
        ),
    }
    return {name: builders[name]() for name in request.tasks}


def batch_count_strata(result: Any) -> pd.DataFrame:
    """PNSB per group stratified by the number of batches it was screened in (Table 1 of the paper)."""
    group = result.task.group_col
    n_batches = result.profiles.groupby(group).size()
    m = result.map.assign(n_batches=lambda t: t[group].map(n_batches))
    m["stratum"] = pd.cut(m["n_batches"], [1, 2, 5, np.inf], labels=["2", "3-5", ">=6"])
    g = m.groupby("stratum", observed=True).agg(
        n_groups=(group, "size"),
        retrieved_pct=("below_corrected_p", "mean"),
        mAP_pct=("mean_average_precision", "mean"),
    )
    g[["retrieved_pct", "mAP_pct"]] *= 100
    return g.reset_index()


def summarize(name: str, result: Any, thresholds: Sequence[float]) -> dict[str, Any]:
    maps = result.map["mean_average_precision"]
    row: dict[str, Any] = {
        "task": name,
        "status": "ok",
        "group_column": result.task.group_col,
        "n_profiles": len(result.profiles),
        "n_queries": len(result.ap),
        "n_groups": len(result.map),
        "mAP": result.mean_map,
        "accuracy": result.accuracy,
        "fraction_retrieved": result.fraction_retrieved,
    }
    for t in thresholds:
        row[f"n_groups_map_ge_{t:g}"] = int((maps >= t).sum())
    return row


# ---------------------------------------------------------------------------
# 2-D maps
# ---------------------------------------------------------------------------


def embed_2d(profiles: pd.DataFrame, features: list[str], method: str, seed: int) -> np.ndarray:
    """2-D coordinates of the profiles: PCA to at most 50 components, then UMAP or t-SNE."""
    n = len(profiles)
    if n < 4:
        raise ValueError(f"{method} needs at least 4 profiles, got {n}")
    from sklearn.decomposition import PCA

    x = profiles[features].to_numpy(dtype=np.float64)
    k = min(50, n - 1, x.shape[1])
    if x.shape[1] > k:
        x = PCA(n_components=k, random_state=seed).fit_transform(x)
    if method == "umap":
        try:
            import umap
        except ImportError as exc:
            raise ImportError("UMAP coordinates need umap-learn: pip install 'bfs2[profiling]'") from exc
        reducer = umap.UMAP(n_components=2, n_neighbors=min(15, n - 1), min_dist=0.1, random_state=seed)
        return np.asarray(reducer.fit_transform(x))
    if method == "tsne":
        from sklearn.manifold import TSNE

        return np.asarray(
            TSNE(n_components=2, perplexity=min(30.0, (n - 1) / 3), init="pca", random_state=seed).fit_transform(x)
        )
    raise ValueError(f"Unknown embedding method {method!r}; use umap or tsne")


# ---------------------------------------------------------------------------
# Stage
# ---------------------------------------------------------------------------


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for dist in _DEPENDENCIES:
        try:
            out[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            out[dist] = None
    return out


def resolve_feature_table(request: ProfilingRequest) -> Path:
    """The request's table, else the project's main features table (``features.parquet``, then
    the features stage's own ``<source>_features[_<ts>].parquet|csv``, newest first)."""
    if request.feature_table is not None:
        return Path(request.feature_table)
    from ..analytics.track_data import _resolve_features

    pattern, _, files = _resolve_features(request.output_dir)
    if not files:
        return request.output_dir / "features" / "features.parquet"
    return files[0] if len(files) == 1 or not pattern.endswith("/*.parquet") else files[0].parent


def run_profiling_pipeline(request: ProfilingRequest) -> ProfilingResult:
    """Run the profiling stage and write every table under ``<output_dir>/profiling/``."""
    start = time.time()
    out_dir = request.output_dir / PROFILING_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    source = resolve_feature_table(request)
    logger.info("Profiling %s (families %s, backend %s)", source, list(request.feature_families), backend.SOURCE)

    table, features = load_feature_table(source, request.feature_families)
    n_rows = len(table)
    profiles = aggregate_profiles(table, features, request.aggregation_level, request.aggregation_statistic)
    del table
    features, incomplete = drop_incomplete_features(profiles, features)
    if incomplete:
        logger.warning("Profiling drops %d feature columns missing in some profile", len(incomplete))

    def by_family(columns: list[str]) -> dict[str, int]:
        return {f: sum(c.startswith(p) for c in columns) for f, p in FAMILY_PREFIXES.items()}

    families_in = by_family(features)
    logger.info(
        "Profiling: %d %s profiles from %d rows, %d features %s",
        len(profiles),
        request.aggregation_level,
        n_rows,
        len(features),
        families_in,
    )
    if request.tasks and request.batch_column not in profiles.columns:
        # Every task groups on the batch column; a typo here would leave the whole run "not scored".
        # Checked before anything is written, so a failed rerun leaves the previous outputs consistent.
        metadata_columns = [c for c in profiles.columns if str(c).startswith("Metadata_")]
        raise KeyError(
            f"Batch column {request.batch_column!r} is not in the profiles (have {metadata_columns}); "
            "set prof_batch_column."
        )
    outputs: dict[str, str] = {}

    def write(frame: pd.DataFrame, name: str) -> None:
        path = out_dir / name
        if path.suffix == ".parquet":
            frame.to_parquet(path, index=False)
        else:
            frame.to_csv(path, index=False, lineterminator="\n")
        outputs[name] = str(path)

    write(profiles, "profiles_aggregated.parquet")
    controls = control_mask(profiles, request.control_column, request.control_label)
    profiles, features, steps_run = correct_profiles(profiles, features, request, controls)
    profiles[PERTURBATION_COL] = perturbation_key(
        profiles, request.perturbation_columns, controls, request.control_label
    )
    write(profiles, "profiles.parquet")

    r = backend.retrieval
    settings = r.RetrievalSettings(
        null_size=request.null_size,
        threshold=request.fdr_threshold,
        seed=request.seed,
        engine=request.engine,
        aggregation=request.aggregation_statistic,
        exclude_queries=(request.control_label,),
    )
    candidates = profiles[~controls]
    summary: list[dict[str, Any]] = []
    for name, task in build_tasks(request).items():
        logger.info("Profiling: %s on %d non-control profiles", name, len(candidates))
        try:
            result = run_task(candidates, task, features, settings)
        except (ValueError, KeyError) as exc:
            logger.warning("Profiling: %s not scored: %s", name, exc)
            summary.append({"task": name, "status": f"not scored: {exc}", "group_column": task.group_col})
            continue
        except ImportError as exc:
            raise ImportError(f"Retrieval metrics need copairs: pip install 'bfs2[profiling]' ({exc})") from exc
        summary.append(summarize(name, result, request.map_thresholds))
        write(result.map, f"map_{name}.csv")
        write(result.ap, f"ap_{name}.parquet")
        if name == "PNSB":
            write(batch_count_strata(result), "PNSB_by_batch_count.csv")
        logger.info("Profiling: %s mAP %.4f, accuracy %.4f", name, result.mean_map, result.accuracy)
    metrics = pd.DataFrame(summary)
    write(metrics, "metrics_summary.csv")

    key_cols = [
        c
        for c in (
            PLATE_COL,
            WELL_COL,
            SITE_COL,
            request.batch_column,
            PERTURBATION_COL,
            request.annotation_column,
            request.control_column,
        )
        if c in profiles.columns
    ]
    for method in request.embedding_methods:
        xy = embed_2d(profiles, features, method, request.seed)
        write(
            profiles[key_cols].assign(**{f"{method}_1": xy[:, 0], f"{method}_2": xy[:, 1]}), f"embedding_{method}.csv"
        )

    manifest = {
        "stage": "profiling",
        "feature_table": str(source),
        "n_input_rows": n_rows,
        "n_profiles": len(profiles),
        "n_control_profiles": int(controls.sum()),
        "n_features": len(features),
        "features_by_family_in": families_in,
        "features_by_family": by_family(features),
        "features_dropped_incomplete": incomplete,
        "corrections_run": steps_run,
        "harmony_note": "Harmony output columns hold PC coordinates, not the input feature axes"
        if "harmony" in steps_run
        else None,
        "request": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(request).items()},
        "algorithms": backend.SOURCE,
        "versions": _versions(),
        "metrics": summary,
        "outputs": outputs,
        "elapsed_s": round(time.time() - start, 2),
    }
    manifest_path = out_dir / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    return ProfilingResult(
        analysis_id=request.analysis_id,
        run_id=request.run_id,
        success=True,
        output_dir=out_dir,
        profiles_path=out_dir / "profiles.parquet",
        metrics_path=out_dir / "metrics_summary.csv",
        manifest_path=manifest_path,
        n_input_rows=n_rows,
        n_profiles=len(profiles),
        n_features=len(features),
        corrections_run=tuple(steps_run),
        metrics=summary,
    )
