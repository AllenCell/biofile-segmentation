"""
Classification Page for BFS2 Streamlit UI.

Handles cell annotation, model training, and classification with
support for multiple classifier types, GPU acceleration, and feature selection.

Ported from legacy classification_page.py with all features intact.
"""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import streamlit as st

from bfs2.classification.annotations import DEFAULT_MITOTIC_STAGES
from bfs2.classification.class_palette import assign_distinct_colors, find_duplicate_colors
from bfs2.classification.feature_loader import FEATURE_FAMILIES, embedding_model_families, parse_feature_families
from bfs2.features.structure_features import STRUCTURE_MASK_SUFFIXES

# ==================== AVAILABILITY CHECKS ====================
# ==================== ANALYTICS CATALOG HELPERS ====================
from .._analytics_pool import (
    load_pooled_features as _load_pooled_features,
)
from .._analytics_pool import (
    open_global_catalog as _open_global_catalog,
)
from .._analytics_pool import (
    prune_stale_selection as _prune_stale_selection,
)
from .._analytics_pool import (
    safe_multiselect_default as _safe_multiselect_default,
)
from ..assistant_panel import pressed_by_assistant
from ..background_jobs import JobState
from ..model_discovery import (
    build_classification_model_options,
    classification_model_error,
    list_classification_models,
)
from ..params import get_param, get_params, set_param
from ..stage_jobs import active_job, render_job_panel, start_or_attach
from ..state import add_completed_stage, get_state, is_stage_completed, restore_completed_stages_from_disk, set_state
from ..state_manager import sm
from ..ui_kit import media_frame, media_size, page_header, run_bar, section, subsection

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _render_catalog_pool_panel(project_root: Path) -> None:
    """Render the catalog multi-select that pools runs into one training file.

    When the user pools >=1 runs, writes a Parquet to
    {project_root}/classification/pooled_training.parquet and sets
    cls_features_path to that file. The existing single-file selectbox is
    disabled while a pool is active.
    """
    catalog, error = _open_global_catalog()
    with st.expander("Pool runs from feature catalog (cross-run training)", expanded=False):
        if error or catalog is None:
            st.info(error or "Analytics catalog unavailable.")
            if st.button("Disable catalog pool", key="cls_pool_disable_unavail") or pressed_by_assistant(
                "cls_pool_disable_unavail"
            ):
                set_state("cls_features_pool_active", False)
                set_state("cls_selected_runs", [])
            return

        run_ids = sorted(info.run_id for info in catalog.list_runs())
        if not run_ids:
            st.info(
                "No runs registered in the global feature catalog yet. Run "
                "feature extraction (it auto-registers) or call `bfs analytics register`."
            )
            return

        existing_tags = sorted(catalog.list_tags().keys())
        if existing_tags:
            tag_options = ["(no filter)", *existing_tags]
            # Guard against stale session state for dynamic options
            if (
                "cls_pool_tag_filter" not in st.session_state
                or st.session_state["cls_pool_tag_filter"] not in tag_options
            ):
                st.session_state["cls_pool_tag_filter"] = "(no filter)"
            tag_filter = st.selectbox(
                "Filter runs by tag",
                options=tag_options,
                key="cls_pool_tag_filter",
            )
            if tag_filter != "(no filter)":
                run_ids = [info.run_id for info in catalog.list_runs(tag=tag_filter)]

        saved = get_state("cls_selected_runs", []) or []
        default = _safe_multiselect_default(run_ids, saved)
        selected = st.multiselect(
            "Pool these runs into one training set",
            options=run_ids,
            default=default,
            key="cls_selected_runs_widget",
            help="Select one or more registered feature runs. Their rows are unioned "
            "into a single training file used by Train Model and Predict below.",
        )
        set_state("cls_selected_runs", list(selected))

        union_mode = st.radio(
            "Schema mode",
            options=["by_name", "intersect", "all"],
            index=0,
            key="cls_pool_union_mode",
            horizontal=True,
            help=(
                "by_name: keep every column; missing values become NaN. "
                "intersect: keep only columns present in every selected run. "
                "all: assume identical schemas (fails on mismatch)."
            ),
        )

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            do_pool = st.button("Build pooled training set", key="cls_pool_build") or pressed_by_assistant(
                "cls_pool_build"
            )
        with col_b:
            save_tag = st.text_input("Save selection as tag", key="cls_pool_save_tag")
            apply_tag = st.button("Apply tag", key="cls_pool_apply_tag") or pressed_by_assistant("cls_pool_apply_tag")
        with col_c:
            if (
                st.button("Disable pool", key="cls_pool_disable") or pressed_by_assistant("cls_pool_disable")
            ) and get_state("cls_features_pool_active", False):
                set_state("cls_features_pool_active", False)
                set_state("cls_features_path", None)
                st.success("Pool disabled; falling back to single-file selection.")

        if apply_tag:
            tag_name = (save_tag or "").strip()
            if not tag_name:
                st.warning("Enter a tag name before applying.")
            elif not selected:
                st.warning("Select at least one run before applying a tag.")
            else:
                try:
                    for rid in selected:
                        catalog.tag_run(rid, tag_name)
                    st.success(f"Tagged {len(selected)} run(s) with '{tag_name}'.")
                except Exception as e:
                    st.error(f"Could not tag runs: {e}")

        if do_pool:
            if not selected:
                st.warning("Select at least one run to pool.")
            else:
                try:
                    df = _load_pooled_features(catalog, list(selected), union_mode=union_mode)
                    out_dir = project_root / "classification"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    pooled_path = out_dir / "pooled_training.parquet"
                    df.to_parquet(pooled_path, index=False)
                    set_state("cls_features_path", str(pooled_path))
                    set_state("cls_features_pool_active", True)
                    st.success(
                        f"Pooled {len(selected)} run(s): {len(df)} rows, {len(df.columns)} columns -> {pooled_path}"
                    )
                except Exception as e:
                    st.error(f"Failed to pool features: {e}")

        if get_state("cls_features_pool_active", False):
            st.info(f"Pool active. Training/Predict tabs will use: {get_state('cls_features_path')}")


def _theme_type() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


_FIGURE_INK = {"light": "#0F172A", "dark": "#E2E8F0"}
_CURVE_COLORS = {"light": ("blue", "green"), "dark": ("#60A5FA", "#4ADE80")}


def _apply_figure_theme(fig: Figure, theme_type: str) -> str:
    """Make ``fig`` transparent with text, ticks, spines and legend in the app's ink colour; returns that colour."""
    ink = _FIGURE_INK[theme_type]
    fig.patch.set_alpha(0)
    for axes in fig.axes:
        axes.set_facecolor("none")
        axes.title.set_color(ink)
        axes.xaxis.label.set_color(ink)
        axes.yaxis.label.set_color(ink)
        axes.tick_params(colors=ink)
        for spine in axes.spines.values():
            spine.set_color(ink)
        legend = axes.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor("none")
            legend.get_frame().set_edgecolor(ink)
            for text in legend.get_texts():
                text.set_color(ink)
    return ink


def check_cuml_available() -> bool:
    """Check if cuML is available for GPU classification.

    Delegates to the engine probe so the page cannot advertise a backend the
    classifier refuses: a partial install (``cuml`` imports, its
    RandomForest/LabelEncoder do not) satisfied a bare ``import cuml`` here
    while ``LabelClassifier`` silently fell back to sklearn.
    """
    from bfs2.classification.classifier import check_cuml_available as engine_check_cuml_available

    return engine_check_cuml_available()


def cuml_unavailable_reason() -> str | None:
    """The import that made the cuML backend unusable, for the status line."""
    from bfs2.classification.classifier import CUML_UNAVAILABLE_REASON

    return CUML_UNAVAILABLE_REASON


def check_sklearn_available():
    """Check if sklearn is available."""
    try:
        import sklearn  # noqa: F401

        return True
    except ImportError:
        return False


def check_gpu_ridge_available():
    """Check if GPU Ridge classifier is available (sklearn 1.8+ with CuPy)."""
    try:
        import sklearn
        from packaging import version

        if version.parse(sklearn.__version__) >= version.parse("1.8"):
            import cupy  # noqa: F401

            return True
        return False
    except ImportError:
        return False


def get_available_classifiers():
    """Get dict of available classifier types."""
    classifiers = {}
    if check_sklearn_available():
        classifiers.update(
            {
                "random_forest": {"description": "Random Forest - ensemble of decision trees, robust and reliable"},
                "extra_trees": {"description": "Extra Trees - faster variant of Random Forest"},
                "gradient_boosting": {"description": "Gradient Boosting - sequential boosting, often best accuracy"},
                "adaboost": {"description": "AdaBoost - adaptive boosting, good for imbalanced data"},
                "svm": {"description": "Support Vector Machine - effective for high-dimensional data"},
                "logistic_regression": {"description": "Logistic Regression - fast linear classifier"},
                "knn": {"description": "K-Nearest Neighbors - instance-based learning"},
            }
        )
        # Check for optional packages
        try:
            import xgboost  # noqa: F401

            classifiers["xgboost"] = {"description": "XGBoost - high-performance gradient boosting"}
        except ImportError:
            pass
        try:
            import lightgbm  # noqa: F401

            classifiers["lightgbm"] = {"description": "LightGBM - fast gradient boosting"}
        except ImportError:
            pass
        if check_gpu_ridge_available():
            classifiers["ridge_gpu"] = {"description": "GPU Ridge - CuPy-accelerated Ridge classifier"}
    return classifiers


# ==================== HELPER FUNCTIONS ====================


def generate_shortcuts(class_names_list):
    """Generate keyboard shortcuts for class names (letters only, no numbers).

    Uses only keys that don't conflict with napari's default shortcuts.
    Reserved by napari: 1-7 (tools), A, B, D, E, F, I, L, M, O, P, R, S, T, V, X, Y, Z
    Safe keys: C, G, H, J, K, N, Q, U, W
    """
    fallback_keys = list("cghjknquw")
    napari_reserved = set("1234567abdefilmoprstuvxyz")
    used_shortcuts = set()
    shortcuts = {}

    for name in class_names_list:
        first_letter = name[0].lower() if name else None
        if first_letter and first_letter not in napari_reserved and first_letter not in used_shortcuts:
            shortcut = first_letter
        else:
            shortcut = None
            for key in fallback_keys:
                if key not in used_shortcuts:
                    shortcut = key
                    break

        if shortcut:
            used_shortcuts.add(shortcut)
            shortcuts[name] = shortcut
        else:
            shortcuts[name] = ""

    return shortcuts


def load_classes_from_annotation_file(file_path):
    """Load class names from an existing annotation JSON file."""
    try:
        import json

        with open(file_path) as f:
            data = json.load(f)
        if "template" in data and "classes" in data["template"]:
            return [c["name"] for c in data["template"]["classes"]]
        return None
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return None


def _has_zarr_children(path: Path) -> bool:
    """Check if *path* directly contains any ``.zarr`` subdirectories."""
    try:
        return any(p.suffix == ".zarr" for p in path.iterdir() if p.is_dir())
    except OSError:
        return False


_MASK_KEYWORDS = {"mask", "track", "segment", "tracked", "segmented"}


@st.cache_data(ttl=10, show_spinner=False)
def scan_mask_directories(project_root: Path) -> list[tuple[str, str]]:
    """Scan project for available mask directories.

    Cached for 10s so widget reruns don't re-walk the project tree (rglob
    over many .tif files dominated page-toggle latency on large projects).
    """
    available = []

    # Check for tracked masks in tracked/ folder.
    #
    # Match by CONTENT, not by folder name. `get_track_folder_name` appends
    # `_tracked`, so a GUI or `bfs batch` run lands on `tracked/<seg>_tracked` and
    # a name test works -- but `orchestrator.run_tracking(output_dir=...)` takes an
    # explicit directory and applies no naming rule, so a headless/tuning run
    # writes `tracked/<whatever>` full of `*_tracked.tif` and the folder was
    # invisible here while its files were plainly tracked masks. The segmented
    # branch below has always tested content; this one now matches it.
    tracked_root = project_root / "tracked"
    if tracked_root.exists():
        for subdir in sorted(tracked_root.iterdir()):
            if not subdir.is_dir():
                continue
            if subdir.name.endswith("_tracked") or any(subdir.rglob("*_tracked.tif")):
                available.append((f"Tracked - {subdir.name}", f"tracked/{subdir.name}"))

    # Check segmented directory for mask subdirs
    segmented = project_root / "segmented"
    if segmented.exists():
        for subdir in segmented.iterdir():
            if subdir.is_dir():
                if any(subdir.rglob("*_cp_masks*.tif")):
                    available.append((f"Segmentation - {subdir.name}", f"segmented/{subdir.name}"))
                elif any(any(subdir.rglob(f"*{suffix}.tif")) for suffix in STRUCTURE_MASK_SUFFIXES.values()):
                    # Structure instance masks: their labels are the object_id of the
                    # matching <features>_structure_<engine>_C<ch> table.
                    available.append((f"Structure - {subdir.name}", f"segmented/{subdir.name}"))

    # Check for generic Masks directory (legacy)
    masks_path = project_root / "Masks"
    if masks_path.exists():
        available.append(("Masks", "Masks"))

    # Plugin output masks. Plugins write label TIFFs to
    # ``plugin_output/<slug>/labels/`` (canonical type-based layout), so
    # iterate into that subfolder to expose masks for the napari annotator.
    plugin_output_root = project_root / "plugin_output"
    if plugin_output_root.is_dir():
        for sub in sorted(plugin_output_root.iterdir()):
            if not sub.is_dir():
                continue
            labels_sub = sub / "labels"
            if labels_sub.is_dir() and (any(labels_sub.rglob("*.tif")) or any(labels_sub.rglob("*.tiff"))):
                available.append((f"Plugin - {sub.name}/labels", f"plugin_output/{sub.name}/labels"))

    # Check for OME-Zarr postprocessing output (ZarrOut/{tracked,segment,...})
    zarr_out = project_root / "ZarrOut"
    if zarr_out.exists():
        zarr_mask_subdirs = ["tracked", "segment", "segmented", "masks", "TRACK_zarr", "SEG_zarr"]
        for sub_name in zarr_mask_subdirs:
            sub_path = zarr_out / sub_name
            if not sub_path.exists() or not sub_path.is_dir():
                continue
            if _has_zarr_children(sub_path):
                available.append((f"OME-Zarr {sub_name}", f"ZarrOut/{sub_name}"))
            else:
                try:
                    children = sorted(sub_path.iterdir())
                except OSError:
                    continue
                for child in children:
                    if child.is_dir() and _has_zarr_children(child):
                        rel = f"ZarrOut/{sub_name}/{child.name}"
                        available.append((f"OME-Zarr {sub_name}/{child.name}", rel))
        for sub_name in ["TRACK_zarr", "SEG_zarr"]:
            sub_path = project_root / sub_name
            if sub_path.exists() and _has_zarr_children(sub_path):
                available.append((f"OME-Zarr {sub_name}", sub_name))

    return available


@st.cache_data(ttl=10, show_spinner=False)
def scan_image_directories(project_root: Path) -> list[tuple[str, str]]:
    """Scan project for available image/raw directories.

    Cached for 10s; see scan_mask_directories for rationale.
    """
    available = []

    # Check preprocessed directory for image subdirs
    preprocessed = project_root / "preprocessed"
    if preprocessed.exists():
        # Add preprocessed subdirectories
        for subdir in preprocessed.iterdir():
            if subdir.is_dir() and any(subdir.rglob("*.tif")):
                available.append((f"Preprocessed - {subdir.name}", f"preprocessed/{subdir.name}"))

    # Check for common raw directories at project root
    raw_candidates = [
        ("Raw", "Raw"),
        ("Raw_Denoised", "Raw_Denoised"),
        ("FixedOffsetCorrected", "FixedOffsetCorrected"),
        ("BROffsetCorrected", "BROffsetCorrected"),
    ]
    for display_name, dir_name in raw_candidates:
        dir_path = project_root / dir_name
        if dir_path.exists() and any(dir_path.rglob("*.tif")):
            available.append((display_name, dir_name))

    # Check for OME-Zarr postprocessing output (ZarrOut/{Raw,preprocessed,...})
    zarr_out = project_root / "ZarrOut"
    if zarr_out.exists():
        mask_skip = {"tracked", "segment", "segmented", "masks", "track_zarr", "seg_zarr"}
        for subdir in zarr_out.iterdir():
            if not subdir.is_dir():
                continue
            name_lower = subdir.name.lower()
            if name_lower in mask_skip:
                continue
            if _has_zarr_children(subdir):
                available.append((f"OME-Zarr {subdir.name}", f"ZarrOut/{subdir.name}"))
            else:
                try:
                    children = sorted(subdir.iterdir())
                except OSError:
                    continue
                for child in children:
                    if not child.is_dir() or not _has_zarr_children(child):
                        continue
                    if any(kw in child.name.lower() for kw in _MASK_KEYWORDS):
                        continue
                    rel = f"ZarrOut/{subdir.name}/{child.name}"
                    available.append((f"OME-Zarr {subdir.name}/{child.name}", rel))

    return available


@st.cache_data(ttl=10, show_spinner=False)
def scan_prediction_files(project_root: Path) -> list[Path]:
    """Scan project for all available prediction CSV files.

    Searches recursively across the project folder for files matching
    ``*predictions*.csv`` (e.g. ``predictions.csv``, ``all_predictions.csv``,
    ``pos1_predictions.csv``).  Skips version-control and cache directories.

    Returns a deduplicated list sorted by modification time (newest first).
    Cached for 10s; see scan_mask_directories for rationale.
    """
    skip_dirs = {".git", "__pycache__", ".mypy_cache", ".ruff_cache", "node_modules", ".tox", ".venv", "venv"}
    seen: set[Path] = set()
    prediction_files: list[Path] = []

    for path in project_root.rglob("*predictions*.csv"):
        if any(part in skip_dirs for part in path.parts):
            continue
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            prediction_files.append(path)

    prediction_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return prediction_files


def _file_mtime(path_str: str) -> int:
    """Return the file's nanosecond mtime, or 0 if it doesn't exist.

    Returns int (not float) so it can participate in `st.cache_data` keys
    without underscore prefixing (Streamlit excludes ``_``-prefixed params
    from cache hashing).
    """
    try:
        return Path(path_str).stat().st_mtime_ns
    except OSError:
        return 0


@st.cache_data(ttl=60, show_spinner=False)
def _load_features_preview(path_str: str, mtime_ns: int) -> tuple[int, list[str], pd.DataFrame]:
    """Load (row count, column list, 3-row head) for the features file.

    Keyed on path + mtime_ns so edits invalidate the cache. ``mtime_ns``
    must not start with ``_`` — Streamlit drops underscore-prefixed
    parameters from the cache key, which would mask file edits until TTL
    expiry. Cached so the Debug expander doesn't re-read large feature
    files on every rerun.
    """
    from bfs2.classification.feature_table import FeatureTable

    del mtime_ns  # part of the cache key only
    # Streamed: the row count comes from the Parquet metadata (or one pass over
    # a CSV) and the head from the first row block, never the whole table.
    table = FeatureTable.open(path_str)
    first = next(table.iter_frames(), None)
    head = first.head(3).copy() if first is not None else table.read().head(3).copy()
    return table.num_rows, table.columns, head


@st.cache_data(show_spinner=False)
def _feature_table_columns(path_str: str, mtime_ns: int) -> list[str]:
    """The features table's column names from its header alone (Parquet schema or the CSV's first line).

    Keyed on path + mtime_ns like ``_load_features_preview`` but with no TTL: the family picker
    draws on every rerun, and the preview's row count re-reads a whole CSV once a minute.
    """
    from bfs2.classification.feature_table import FeatureTable

    del mtime_ns  # part of the cache key only
    return list(FeatureTable.open(path_str).columns)


@st.cache_data(ttl=60, show_spinner=False)
def _read_model_bytes(path_str: str, mtime_ns: int) -> bytes:
    """Read a trained-model file into memory, keyed on path + mtime_ns.

    See ``_load_features_preview`` for the underscore-prefix caveat.
    Avoids re-reading the (often large) pickle on every page rerun.
    """
    del mtime_ns  # part of the cache key only
    with open(path_str, "rb") as f:
        return f.read()


def get_default_mitotic_classes():
    """Return default mitotic stage class names."""
    return [c["name"] for c in DEFAULT_MITOTIC_STAGES]


# ==================== MAIN RENDER FUNCTION ====================


def render_classification_page():
    """Render the Classification page."""
    page_header("Classify", "Train classifiers and predict cell phenotypes using extracted features.")

    params = get_params()
    project_root = Path(get_state("project_root", "project"))

    # Dual nuclei banner: point users at the derived ratio features when a
    # dual H2B experiment is configured.
    try:
        _primary_nuc = int(get_param(params, "nuclei_channel_index", 0))
        _secondary_nuc = int(get_param(params, "nuclei_channel_index_secondary", -1))
    except (TypeError, ValueError):
        _primary_nuc, _secondary_nuc = 0, -1
    if _secondary_nuc >= 0 and _secondary_nuc != _primary_nuc:
        _prefix = f"nuclei_C{_primary_nuc}_C{_secondary_nuc}"
        st.info(
            f"**Dual nuclei experiment detected.** For cell-line classification, the "
            f"recommended discriminating feature is **`{_prefix}_normdiff`** "
            f"(range -1..+1, symmetric, scale-invariant). Two alternatives are also "
            f"available: `{_prefix}_ratio` (range 0..1) and `{_prefix}_log2ratio` "
            f"(unbounded). These columns are computed automatically during feature "
            f"extraction from the per-channel nuclei intensity means."
        )

    # Check prerequisites - also check for feature files on disk
    features_dir = project_root / "features"
    features_legacy = project_root / "FEATURES"
    has_features = (
        features_dir.exists() and (any(features_dir.glob("*.parquet")) or any(features_dir.glob("*.csv")))
    ) or (features_legacy.exists() and any(features_legacy.glob("*.csv")))

    if not is_stage_completed("features") and not has_features:
        st.warning("Please run feature extraction first (Features tab). Classification requires extracted features.")

        if st.button("Scan Project for Existing Data", key="scan_project_cls") or pressed_by_assistant(
            "scan_project_cls"
        ):
            restore_completed_stages_from_disk(project_root)
            st.rerun()
    elif has_features and not is_stage_completed("features"):
        add_completed_stage("features", save_to_csv=True)
        st.info("Detected existing feature files.")

    # Show availability status
    CUML_AVAILABLE = check_cuml_available()
    SKLEARN_AVAILABLE = check_sklearn_available()
    GPU_RIDGE_AVAILABLE = check_gpu_ridge_available()
    AVAILABLE_CLASSIFIERS = get_available_classifiers()

    col_status1, col_status2, col_status3 = st.columns(3)
    with col_status1:
        if CUML_AVAILABLE:
            st.success("GPU RandomForest (cuML)")
        else:
            reason = cuml_unavailable_reason()
            st.info(
                f"GPU RandomForest unavailable (cuML - Linux): {reason}"
                if reason
                else "GPU RandomForest unavailable (cuML - Linux)"
            )
    with col_status2:
        if GPU_RIDGE_AVAILABLE:
            st.success("GPU Ridge (sklearn 1.8 + CuPy)")
        else:
            st.info("GPU Ridge unavailable")
    with col_status3:
        if SKLEARN_AVAILABLE:
            st.success("CPU classifiers (sklearn)")
        else:
            st.warning("CPU classifiers unavailable")

    # Create tabs for workflow
    tabs = st.tabs(
        [
            "Annotation Template",
            "Launch Annotator",
            "Training Data",
            "Train Model",
            "Pool Projects",
            "Predict",
            "Model Management",
            "Benchmark",
        ],
        # Keyed, so the Claude assistant can open the tab of a button it presses.
        key="classification_tab",
        on_change="rerun",
    )

    # ==================== ANNOTATION TEMPLATE ====================
    with tabs[0]:
        render_annotation_template_tab(params, project_root)

    # ==================== LAUNCH ANNOTATOR ====================
    with tabs[1]:
        render_launch_annotator_tab(params, project_root)

    # ==================== TRAINING DATA ====================
    with tabs[2]:
        render_training_data_tab(params, project_root)

    # ==================== TRAIN MODEL ====================
    with tabs[3]:
        render_train_model_tab(params, project_root, CUML_AVAILABLE, AVAILABLE_CLASSIFIERS)

    # ==================== POOL PROJECTS ====================
    with tabs[4]:
        render_pool_projects_tab(params, project_root)

    # ==================== PREDICT ====================
    with tabs[5]:
        render_predict_tab(params, project_root)

    # ==================== MODEL MANAGEMENT ====================
    with tabs[6]:
        render_model_management_tab(params, project_root)

    # ==================== BENCHMARK ====================
    with tabs[7]:
        render_benchmark_tab(params, project_root, AVAILABLE_CLASSIFIERS)


# ==================== TAB RENDERERS ====================


def render_pool_projects_tab(params: dict, project_root: Path):
    """Train one classifier across several project roots.

    Deliberately a separate tab from Train Model rather than a checkbox on it.
    Pooling changes what a model *means* — it is no longer "the model for this
    plate" — and the prerequisites are properties of the data that no code
    here can verify. Making it a distinct, explicit action keeps pooling from
    happening by accident.
    """
    section("Pool Training Data Across Projects")
    st.caption(
        "Combine annotated cells from several project roots into one classifier. "
        "Each project keeps its identity (`dataset_id`), which is what makes the "
        "leave-one-plate-out check below possible."
    )

    from bfs2.classification.multi_project import discover_poolable_projects

    # Browse a folder, pick from what is actually poolable. A free-text box
    # made every typo a runtime error and recorded nothing.
    default_search = str(get_param(params, "cls_pool_search_dir", "") or "") or str(project_root.parent)
    # Seed session state instead of passing `value=` alongside `key=`: the CSV
    # hydration has already written this key, and supplying both makes
    # Streamlit warn and silently prefer one over the other. Seeding on falsy
    # (not just missing) matters because hydration writes "" when the CSV has
    # no value yet, which would leave the box empty and throw away the
    # project_root.parent default.
    if not st.session_state.get("cls_pool_search_dir"):
        st.session_state["cls_pool_search_dir"] = default_search
    search_dir = st.text_input(
        "Folder containing your projects",
        help="Scanned one level deep for projects that have both a features CSV and an annotations file.",
        key="cls_pool_search_dir",
    )

    candidates = discover_poolable_projects(search_dir) if search_dir else []
    if not candidates:
        st.warning(
            f"No poolable projects found under {search_dir or '(none set)'}. A project needs a CSV under "
            "`features/` and a JSON or CSV under `annotations/` — the two files pooling reads."
        )

    labels = {p.name: str(p) for p in candidates}
    # Re-seed from the params CSV so a reopened session shows the same choice,
    # dropping any project that has since moved rather than failing on it.
    saved = [r.strip() for r in str(get_param(params, "cls_pool_project_roots", "") or "").split(";") if r.strip()]
    saved_names = [name for name, path in labels.items() if path in saved]
    missing = [r for r in saved if r not in labels.values()]
    if missing:
        st.info(f"{len(missing)} previously pooled project(s) are not under this folder: {missing}")

    # Validated against the options that exist right now. A saved selection
    # naming a project since renamed, moved, or scanned from a different folder
    # is not a valid default, and default= alongside key= makes Streamlit raise
    # InvalidOptionValue rather than fall back.
    pool_options = sorted(labels)
    chosen = st.multiselect(
        "Projects to pool",
        options=pool_options,
        default=_safe_multiselect_default(pool_options, saved_names),
        help="Each becomes one dataset_id. Leave-one-plate-out holds each of these out in turn.",
        key="cls_pool_projects",
    )
    roots = [labels[name] for name in chosen]

    # Recorded in the processing parameters CSV, so which projects a model was
    # pooled from is answerable from the run's config and not only from memory.
    # set_param(name, value) — it fetches the params dict itself. NOT
    # symmetric with get_param(params, name, default), and passing params
    # here put a dict in the `name` slot: `params[{...}] = ...` ->
    # "TypeError: unhashable type: 'dict'", which crashed the whole page.
    set_param("cls_pool_project_roots", ";".join(roots))
    set_param("cls_pool_search_dir", search_dir)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        batch_normalize = st.selectbox(
            "Per-batch normalization",
            options=["auto", "on", "off"],
            index=0,
            help=(
                "auto measures the batch effect first and enables normalization only if the "
                "plates actually disagree — that measurement is the point, not a formality."
            ),
            key="cls_pool_batch_norm",
        )
    with col_b:
        threshold = st.number_input(
            "Auto threshold (accuracy gap)",
            min_value=0.0,
            max_value=1.0,
            value=0.05,
            step=0.01,
            help=(
                "Accuracy is the fraction of held-out cells whose predicted class matches your "
                "annotation. The gap is (random-split accuracy - leave-one-plate-out accuracy): "
                "how much the model loses on a plate it has never seen. Above this value, auto "
                "turns per-batch normalization on. There is no universally right number — it "
                "depends on how much error your downstream use tolerates."
            ),
            key="cls_pool_threshold",
        )
    with col_c:
        cv_folds = st.number_input("CV folds (baseline)", min_value=2, max_value=10, value=5, key="cls_pool_folds")

    measure_only = st.checkbox(
        "Measure only (do not train a model)",
        value=False,
        help="Answers 'can these plates be pooled at all?' without committing to a model.",
        key="cls_pool_measure_only",
    )

    # Streamlit reruns the whole script on every widget interaction, so a bare
    # `if not st.button(): return` erased the results the moment the user
    # touched anything else — including the Save button below, which was
    # therefore unreachable. Run on click, persist, and render from state.
    if run_bar("cls_pool_run").run:
        set_state("cls_pool_result", None)
    elif get_state("cls_pool_result") is not None:
        stored = get_state("cls_pool_result")
        _render_pool_result(stored["result"], stored["manifest"], project_root, stored["measure_only"])
        return
    else:
        return

    if len(roots) < 2 and not measure_only:
        st.warning(
            "Pooling needs two or more projects. With one, leave-one-plate-out cannot run, "
            "so there is no way to check whether the result travels."
        )

    try:
        from bfs2.classification.multi_project import (
            manifest_from_projects,
            run_multi_project_training,
        )
    except ImportError as exc:
        st.error(f"Multi-project training unavailable: {exc}")
        return

    _normalize_modes: dict[str, str | bool] = {"auto": "auto", "on": True, "off": False}
    normalize: str | bool = _normalize_modes[batch_normalize]

    with st.spinner("Loading projects, measuring the batch effect, training..."):
        try:
            manifest = manifest_from_projects(roots)
            result = run_multi_project_training(
                manifest,
                batch_normalize=normalize,
                batch_effect_threshold=float(threshold),
                cv_folds=int(cv_folds),
            )
        except (ValueError, FileNotFoundError) as exc:
            st.error(str(exc))
            return

    set_state("cls_pool_result", {"result": result, "manifest": manifest, "measure_only": measure_only})
    _render_pool_result(result, manifest, project_root, measure_only)


def _render_pool_result(result: dict, manifest, project_root: Path, measure_only: bool):
    """Show the evidence, then offer to save. Extracted so it stays testable."""
    st.success(f"Pooled {result['n_rows']} labelled rows from {result['assembly']['n_datasets']} project(s)")

    for problem in result["prerequisites"]["problems"]:
        st.error(f"Prerequisite: {problem}")
    for warning in result["prerequisites"]["warnings"]:
        st.warning(f"Prerequisite: {warning}")

    assembly = result["assembly"]
    st.dataframe(
        pd.DataFrame(
            {"dataset_id": list(assembly["rows_per_dataset"]), "rows": list(assembly["rows_per_dataset"].values())}
        ),
        hide_index=True,
    )
    if assembly["dropped_features"]:
        st.warning(
            "These feature columns are not present in every project and were dropped: "
            + "; ".join(f"{name}: {len(cols)}" for name, cols in assembly["dropped_features"].items())
        )

    subsection("Does this model travel to an unseen plate?")
    effect = result.get("batch_effect") or {}
    if "error" in effect:
        st.warning(f"Batch effect could not be measured: {effect['error']}")
    elif effect:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Random-split accuracy", f"{effect['random_split']['accuracy']:.3f}")
        col2.metric("Leave-one-plate-out (pooled)", f"{effect['leave_one_plate_out']['pooled_accuracy']:.3f}")
        col3.metric("Gap", f"{effect['accuracy_gap']:.3f}")
        col4.metric("Leave-one-plate-out (plate mean)", f"{effect['leave_one_plate_out']['mean_accuracy']:.3f}")
        st.caption(
            "Random-split puts rows from every plate in every fold, so it flatters the model. "
            "Leave-one-plate-out is the real deployment case. The gap is the batch effect: "
            "random-split minus the pooled score, both row-weighted over the same rows. "
            "The plate mean weights every plate equally instead, so it does not subtract from "
            "the baseline."
        )
    st.info(result["batch_normalize_decision"])

    groups = result.get("feature_groups") or {}
    if groups and "error" not in groups:
        subsection("Which features travel?")
        st.caption(
            "The same leave-one-plate-out score, run on shape features and on intensity/texture "
            "features separately. If morphology holds up while intensity collapses, dropping the "
            "intensity features is a configuration change and needs no normalization at all. "
            "The split is by column name, so check the counts below against what you expect."
        )
        rows = []
        for name, scores in sorted(groups.items()):
            if "error" in scores:
                rows.append({"feature group": name, "leave-one-plate-out": "n/a", "note": scores["error"]})
            else:
                rows.append(
                    {
                        "feature group": name,
                        "leave-one-plate-out": round(scores["mean_accuracy"], 3),
                        "balanced": round(scores["mean_balanced_accuracy"], 3),
                        "plates scored": scores["n_batches_scored"],
                    }
                )
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    validation = result.get("validation") or {}
    if "error" in validation:
        st.warning(f"Leave-one-plate-out not run: {validation['error']}")
    elif validation.get("per_batch"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "held-out plate": name,
                        "accuracy": round(scores["accuracy"], 3),
                        "balanced accuracy": round(scores["balanced_accuracy"], 3),
                        "rows": scores["n_test"],
                    }
                    for name, scores in sorted(validation["per_batch"].items())
                ]
            ),
            hide_index=True,
        )

    if measure_only:
        st.info("Measure only — a model was trained for the validation above, but not saved.")
        return

    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_name = f"pooled_classifier_{timestamp}.pkl"
    name = st.text_input("Save pooled model as", value=default_name, key="cls_pool_model_name")
    if st.button("Save pooled model", key="cls_pool_save") or pressed_by_assistant("cls_pool_save"):
        # `name` is free text. "../../x.pkl" or an absolute path would escape
        # models_dir and write a pickle wherever it pointed, so the name must be
        # a bare .pkl filename with no directory part at all.
        requested = Path(name.strip())
        if requested.name != name.strip() or requested.suffix.lower() != ".pkl":
            st.error(
                f"'{name}' is not a valid model name. Use a plain filename ending in .pkl "
                "with no folders in it — the model is always written to the project's models/ folder."
            )
            return
        out_path = models_dir / requested.name
        # trainer.save(), so the Predict tab can actually load it: prediction
        # goes through ClassifierTrainer.load, which needs model_type,
        # model_params and feature_names. batch_normalized rides along in that
        # bundle and is re-applied per predicted plate at inference.
        result["trainer"].save(out_path)
        manifest_path = out_path.with_name(f"{out_path.stem}_manifest.json")
        manifest.save(manifest_path)
        st.success(f"Saved {out_path.name} and {manifest_path.name}")


def render_annotation_template_tab(params: dict, project_root: Path):
    """Render annotation template selection tab."""
    section("Annotation Template")
    st.caption("Select or customize the annotation classes for classification")

    # Check for existing annotation files
    annotations_dir = project_root / "annotations"
    existing_annotation_files = []
    if annotations_dir.exists():
        # Newest first: annotation files accumulate one per save, and the one
        # you want is nearly always the most recent. Matches the ordering the
        # "Continue existing annotation file" picker already uses.
        existing_annotation_files = sorted(
            annotations_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

    # Template source selection
    template_options = ["Mitotic Stages (Default)", "Custom Classes"]
    if existing_annotation_files:
        template_options.append("Load from Annotation File")

    sm.radio(
        "Template Source",
        "cls_template_source",
        options=template_options,
        default="Mitotic Stages (Default)",
        horizontal=True,
        help="Choose where to get class definitions from",
    )

    # Initialize class_names based on source
    if sm.get("cls_template_source") == "Mitotic Stages (Default)":
        class_names = get_default_mitotic_classes()
        shortcuts = generate_shortcuts(class_names)

    elif sm.get("cls_template_source") == "Load from Annotation File":
        ann_file_names = [f.name for f in existing_annotation_files]
        # A file deleted between reruns leaves a stored value that is no longer
        # an option, and Streamlit raises InvalidOptionValue on render.
        _prune_stale_selection("cls_load_ann_file", ann_file_names)
        selected_ann_file = st.selectbox(
            "Select Annotation File",
            options=ann_file_names,
            key="cls_load_ann_file",
            help="Load class definitions from an existing annotation file",
        )
        loaded_classes = load_classes_from_annotation_file(annotations_dir / selected_ann_file)
        if loaded_classes:
            class_names = loaded_classes
            shortcuts = generate_shortcuts(class_names)
            st.success(f"Loaded {len(class_names)} classes from {selected_ann_file}")
        else:
            st.warning("Could not load classes from file, using defaults")
            class_names = get_default_mitotic_classes()
            shortcuts = generate_shortcuts(class_names)

    else:  # Custom Classes
        if "cls_custom_class_list" not in st.session_state:
            st.session_state.cls_custom_class_list = ["healthy", "apoptotic", "mitotic", "other"]

        current_shortcuts = generate_shortcuts(st.session_state.cls_custom_class_list)

        subsection("Edit Classes")

        # Show classes with remove buttons
        classes_to_remove = []
        for i, cls_name in enumerate(st.session_state.cls_custom_class_list):
            col_cls, col_rm = st.columns([4, 1])
            with col_cls:
                shortcut = current_shortcuts.get(cls_name, "")
                st.text(f"  [{shortcut}] {cls_name}" if shortcut else f"  [ ] {cls_name}")
            with col_rm:
                if st.button("", key=f"cls_remove_{i}", help=f"Remove {cls_name}"):
                    classes_to_remove.append(cls_name)

        for cls in classes_to_remove:
            st.session_state.cls_custom_class_list.remove(cls)
            st.rerun()

        # Add new class
        col_add1, col_add2 = st.columns([3, 1])
        with col_add1:
            new_class_name = st.text_input(
                "New Class Name",
                value="",
                key="cls_new_class_input",
                placeholder="Enter new class name...",
                label_visibility="collapsed",
            )
        with col_add2:
            if st.button("Add", key="cls_add_class") or pressed_by_assistant("cls_add_class"):
                if new_class_name.strip():
                    if new_class_name.strip() not in st.session_state.cls_custom_class_list:
                        st.session_state.cls_custom_class_list.append(new_class_name.strip())
                        st.rerun()
                    else:
                        st.warning("Class already exists")

        class_names = st.session_state.cls_custom_class_list
        shortcuts = current_shortcuts

    # Store in session state for other tabs
    set_state("cls_class_names", class_names)
    set_state("cls_shortcuts", shortcuts)

    # Display all classes with shortcuts and color pickers
    st.divider()
    subsection("Annotation Classes, Colors & Keyboard Shortcuts")

    # Initialize class colors from session state or defaults
    class_colors = get_state("cls_class_colors", {})
    if not isinstance(class_colors, dict):
        class_colors = {}

    # Defaults are resolved for the whole class list at once so no two classes
    # start on the same color. Picking them independently as
    # `palette[i % len(palette)]` wrapped past 10 classes, and could also hand
    # a new class the color already remembered by name for another one.
    default_colors = assign_distinct_colors(class_names, class_colors)

    num_cols = min(3, len(class_names)) if class_names else 1
    cols = st.columns(num_cols)

    for i, cls_name in enumerate(class_names):
        col_idx = i % num_cols
        shortcut = shortcuts.get(cls_name, "")
        default_color = default_colors.get(cls_name, "#A9A9A9")
        with cols[col_idx]:
            col_label, col_color = st.columns([3, 1])
            with col_label:
                if shortcut:
                    st.markdown(f"**`[{shortcut}]`** {cls_name}")
                else:
                    st.markdown(f"**`[ ]`** {cls_name}")
            with col_color:
                color = st.color_picker(
                    cls_name, value=default_color, key=f"cls_color_{cls_name}", label_visibility="collapsed"
                )
                class_colors[cls_name] = color

    set_state("cls_class_colors", class_colors)

    # Defaults can no longer collide, but the pickers above are free-form, so
    # two classes can still be set to the same color by hand. Warn rather than
    # silently reassigning: class color is the only thing telling annotated
    # cells apart in the napari canvas, so a duplicate makes the overlay lie
    # about what has been labeled — but overriding a deliberate pick would be
    # its own surprise.
    duplicate_colors = find_duplicate_colors(class_colors)
    if duplicate_colors:
        clashes = "; ".join(f"{color} — {', '.join(names)}" for color, names in duplicate_colors.items())
        st.warning(
            f"These classes share a color and will be indistinguishable in Napari: {clashes}. "
            "Give each class its own color."
        )

    st.caption(f"Total: {len(class_names)} classes. Press the shortcut key in Napari to quickly assign a class.")

    # Save to params
    set_param("cls_custom_classes", ",".join(class_names), save=True)


def _parse_voxel(value: object, default: float) -> float:
    """A voxel size from the params CSV, guarding None and blank strings.

    Module level because both the annotator launcher and the sheet reviewer read
    the same canonical `voxel_z_um` / `voxel_xy_um` keys; a second copy is how
    the two ended up disagreeing about the scale in the first place.
    """
    text = "" if value is None else str(value).strip()
    try:
        return float(text) if text else default
    except ValueError:
        return default


def render_launch_annotator_tab(params: dict, project_root: Path):  # pragma: no cover
    """Render Napari annotator launch tab."""
    section("Launch Napari Annotator")
    st.caption("Launch Napari with the annotation widget to interactively label cells for training")

    class_names = get_state("cls_class_names", get_default_mitotic_classes())

    # Source Selection
    subsection("Data Sources")
    col_src1, col_src2 = st.columns(2)

    with col_src1:
        # Image/Raw source selector - multiselect for multiple image layers
        available_image_dirs = scan_image_directories(project_root)

        if available_image_dirs:
            image_options = dict(available_image_dirs)
            image_option_keys = list(image_options.keys())
            default_image_selections = [image_option_keys[0]] if image_option_keys else []
            sm.multiselect(
                "Image Sources (Raw/Preprocessed)",
                "cls_annotation_image_sources",
                options=image_option_keys,
                default=default_image_selections,
                help="Select one or more directories containing raw/preprocessed images",
            )
            selected_images = sm.get("cls_annotation_image_sources") or []
            image_dirs = [project_root / image_options[img] for img in selected_images]
        else:
            selected_images = []
            image_dirs = []
            st.warning("No image directories found.")

    with col_src2:
        # Mask source selector - multiselect for multiple mask layers
        available_mask_dirs = scan_mask_directories(project_root)

        if available_mask_dirs:
            mask_options = dict(available_mask_dirs)
            mask_option_keys = list(mask_options.keys())
            default_mask_selections = [mask_option_keys[0]] if mask_option_keys else []
            sm.multiselect(
                "Mask Sources for Annotation",
                "cls_annotation_mask_sources",
                options=mask_option_keys,
                default=default_mask_selections,
                help="Select one or more mask directories for cell annotation",
            )
            selected_masks = sm.get("cls_annotation_mask_sources") or []
            mask_dirs = [project_root / mask_options[msk] for msk in selected_masks]
        else:
            selected_masks = []
            mask_dirs = []
            st.warning("No mask directories found. Run segmentation or tracking first.")

    # Tracking results selector — supplies the object_id_to_track_id.csv LUT so
    # the annotation table's Track ID column populates. The LUT lives in the
    # tracking output, which is usually a different folder than the segmentation
    # masks selected above. "Auto-detect" lets the annotator find it in the
    # project's tracked/ folder.
    tracking_options = {"Auto-detect (search tracked/ folder)": None}
    for label, rel in available_mask_dirs:
        if rel.startswith("tracked/"):
            tracking_options[label] = rel
    tracking_keys = list(tracking_options.keys())
    sm.selectbox(
        "Tracking results (Track ID LUT)",
        "cls_annotation_tracking_dir",
        options=tracking_keys,
        default=tracking_keys[0],
        help="Folder containing {scene}/object_id_to_track_id.csv. Auto-detect searches the project's tracked/ folder.",
    )
    selected_tracking_key = sm.get("cls_annotation_tracking_dir")
    tracking_rel = tracking_options.get(selected_tracking_key)
    tracking_dir = (project_root / tracking_rel) if tracking_rel else None

    # Annotation file settings
    subsection("Annotation Settings")

    annotations_dir = project_root / "annotations"
    annotations_dir.mkdir(exist_ok=True)

    sm.radio(
        "Annotation File Mode",
        "cls_ann_file_mode",
        options=["New annotation file", "Continue existing annotation file"],
        default="New annotation file",
        horizontal=True,
        help="Create a new annotation file or continue adding to an existing one",
    )

    ann_file_mode = sm.get("cls_ann_file_mode")

    if ann_file_mode == "Continue existing annotation file":
        existing_ann_files = sorted(
            annotations_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if existing_ann_files:
            ann_file_options = [f.name for f in existing_ann_files]
            sm.selectbox(
                "Existing Annotation File",
                "cls_ann_existing_file",
                options=ann_file_options,
                default=ann_file_options[0],
                help="Select an existing annotation file to continue adding annotations",
            )
        else:
            st.warning("No existing annotation files found in annotations/ directory.")
    else:
        col_ann1, col_ann2 = st.columns(2)
        with col_ann1:
            sm.text_input(
                "Annotation File Name",
                "cls_annotation_save_name",
                default="annotations",
                help="Base name for saving annotations",
            )
        with col_ann2:
            sm.checkbox(
                "Add timestamp to filename",
                "cls_ann_add_timestamp",
                default=True,
                help="Append datetime to prevent overwriting existing files",
            )

    # Option to load predictions for viewing
    st.divider()
    subsection("View Predictions (Optional)")

    predictions_file_path = None
    prediction_files = scan_prediction_files(project_root)

    if prediction_files:
        # Show relative paths so the user can distinguish sources
        prediction_labels = [str(f.relative_to(project_root)) for f in prediction_files]
        prediction_options = ["None"] + prediction_labels
        selected_predictions = st.selectbox(
            "View Predictions",
            options=prediction_options,
            key="cls_view_predictions",
            help="Optionally load classifier predictions to view in napari",
        )
        if selected_predictions != "None":
            predictions_file_path = project_root / selected_predictions
            st.caption(f"Selected: {predictions_file_path}")
    else:
        st.caption("No prediction files found")

    st.divider()

    if run_bar("launch_napari_annotator", run_label="Launch Napari Annotator").run:
        if not mask_dirs:
            st.error("No mask directory available for annotation")
        elif not image_dirs:
            st.error("No image directory selected for visualization")
        else:
            try:
                # First selected dir is primary, rest are additional
                mask_dir = mask_dirs[0]
                raw_dir = image_dirs[0]

                if not raw_dir.exists():
                    st.error(f"Image directory not found: {raw_dir}")
                else:
                    annotations_dir = project_root / "annotations"
                    annotations_dir.mkdir(exist_ok=True)

                    ann_file_mode = sm.get("cls_ann_file_mode")
                    if ann_file_mode == "Continue existing annotation file":
                        selected_existing = sm.get("cls_ann_existing_file")
                        if not selected_existing:
                            st.error("No existing annotation file selected")
                            return
                        annotations_file = annotations_dir / selected_existing
                    else:
                        ann_save_name = sm.get("cls_annotation_save_name") or "annotations"
                        if sm.get("cls_ann_add_timestamp"):
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            annotations_file = annotations_dir / f"{ann_save_name}_{timestamp}.json"
                        else:
                            annotations_file = annotations_dir / f"{ann_save_name}.json"

                    # Launch annotator as a module (works in both dev and installed modes)
                    voxel_z = _parse_voxel(get_param(params, "voxel_z_um", None), 1.0)
                    voxel_xy = _parse_voxel(get_param(params, "voxel_xy_um", None), 1.0)

                    # When predictions are selected, extract class names
                    # from the predictions file so annotation classes stay
                    # in sync with prediction colours.
                    launch_class_names = class_names
                    if predictions_file_path is not None and predictions_file_path.exists():
                        try:
                            pred_df = pd.read_csv(predictions_file_path, usecols=["predicted_class"])
                            pred_classes = [
                                c for c in pred_df["predicted_class"].dropna().unique().tolist() if c != "uncertain"
                            ]
                            if pred_classes:
                                launch_class_names = pred_classes
                        except Exception:
                            pass  # fall back to template classes

                    cmd = [
                        sys.executable,
                        # Unbuffered: redirected stdout is block-buffered, so a
                        # hard crash would drop the last several KB of the log.
                        "-u",
                        "-m",
                        "bfs2.scripts.launch_annotator",
                        "--raw_dir",
                        str(raw_dir),
                        "--mask_dir",
                        str(mask_dir),
                        "--annotations_file",
                        str(annotations_file),
                        "--classes",
                        ",".join(launch_class_names),
                        "--voxel_z",
                        str(voxel_z),
                        "--voxel_xy",
                        str(voxel_xy),
                    ]

                    # Pass explicit tracking dir (Track ID LUT) when chosen;
                    # otherwise the annotator auto-discovers it.
                    if tracking_dir is not None:
                        cmd.extend(["--tracking_dir", str(tracking_dir)])

                    # Pass additional dirs for multi-source layers
                    additional_mask = [str(d) for d in mask_dirs[1:]]
                    additional_raw = [str(d) for d in image_dirs[1:]]
                    if additional_mask:
                        cmd.extend(["--additional_mask_dirs", ",".join(additional_mask)])
                    if additional_raw:
                        cmd.extend(["--additional_raw_dirs", ",".join(additional_raw)])

                    # Pass user-defined class colors if available
                    launch_class_colors = get_state("cls_class_colors", {})
                    if isinstance(launch_class_colors, dict) and launch_class_colors:
                        import json

                        cmd.extend(["--class_colors", json.dumps(launch_class_colors)])

                    if predictions_file_path is not None and predictions_file_path.exists():
                        cmd.extend(["--predictions_file", str(predictions_file_path)])

                    # Launch in background with output captured to a
                    # timestamped log file under <project_root>/logs, the same
                    # directory configure_logging() and the Visualize page use.
                    # These are crash logs, not performance artifacts, so there
                    # is exactly one place to look after napari dies.
                    # Exclusive creation, not a timestamp plus mode "w": a
                    # formatted clock value is an identifier only by luck, and
                    # two launches in the same tick would truncate each
                    # other's log — losing exactly the crash log someone
                    # double-clicked to capture.
                    # "annotator_", not "napari_": the Visualize page writes
                    # napari_launch_<ts>.log into this same directory now.
                    from bfs2.utils.logging_setup import open_new_log_file

                    log_file, log_fh = open_new_log_file(project_root / "logs", "annotator_launch_")
                    try:
                        # sys.platform, not platform.system(): the checker treats
                        # the former as a platform guard, so CREATE_NEW_CONSOLE
                        # resolves.
                        if sys.platform == "win32":
                            proc = subprocess.Popen(
                                cmd,
                                stdout=log_fh,
                                stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NEW_CONSOLE,
                            )
                        else:
                            proc = subprocess.Popen(
                                cmd,
                                stdout=log_fh,
                                stderr=subprocess.STDOUT,
                            )
                    finally:
                        # Close parent's handle — child process has its own copy
                        log_fh.close()

                    # Brief poll to detect immediate crashes
                    time.sleep(1.5)
                    exit_code = proc.poll()

                    if exit_code is not None:
                        # Process already exited - it crashed
                        log_contents = log_file.read_text(encoding="utf-8", errors="replace")
                        st.error("Napari annotator exited immediately (likely a crash).")
                        st.info(f"Exit code: {exit_code}")
                        if log_contents.strip():
                            st.markdown("**Error log:**")
                            st.code(log_contents[-3000:])
                        else:
                            st.warning(
                                "No output was captured. The crash may have occurred "
                                "at the C level (e.g., Qt platform plugin failure). "
                                "Try running the command manually in a terminal to see the error."
                            )
                        st.code(" ".join(cmd), language="bash")
                    else:
                        st.success(f"Launched Napari annotator with classes: {', '.join(launch_class_names)}")
                        st.info(f"Annotations will be saved to: {annotations_file}")
                        st.info(f"Launch log: {log_file}")
                        if predictions_file_path is not None:
                            st.info(f"Predictions loaded from: {predictions_file_path}")

            except Exception as e:
                st.error(f"Failed to launch Napari annotator: {e}")
                import traceback

                st.code(traceback.format_exc())

    _render_sheet_reviewer_panel(project_root, image_dirs=image_dirs, mask_dirs=mask_dirs, params=params)


def _render_sheet_reviewer_panel(project_root: Path, image_dirs=None, mask_dirs=None, params=None):  # pragma: no cover
    """Launch the contact-sheet reviewer on an export already on disk.

    Sits beside the annotator launcher because it is the other half of the same
    loop: the annotator exports sheets, this steps through them and writes the
    corrections back as a new stamped annotation file. Without a launcher here
    the reviewer is reachable only by typing a CLI command, which in practice
    means it does not get used.
    """
    from bfs2.visualization.sheet_review_launch import (
        build_reviewer_command,
        find_index_csvs,
        launch_reviewer,
    )

    st.markdown("---")
    section("Review Contact Sheets")
    st.caption(
        "Step through an exported sheet, correct classes with the annotator's own shortcuts, "
        "flag bad masks, and append the corrections to a NEW timestamped annotation file. "
        "The original is never modified."
    )

    sheets = find_index_csvs(project_root)
    if not sheets:
        st.info(
            "No exported contact sheets found. Launch the annotator and use "
            "'Export contact sheets' (annotations or disagreements) to make one."
        )
        return

    annotations_dir = project_root / "annotations"
    annotation_files = sorted(annotations_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not annotation_files:
        st.warning("No annotations JSON in the project; the reviewer appends to a copy of one.")
        return

    # sm.* rather than st.*: Streamlit garbage-collects the state of widgets that
    # were not rendered on the last run, so a bare st.selectbox here silently
    # reverts to its first option every time the user visits another page and
    # comes back. sm.selectbox also validates the stored value against the
    # current options, so an export that has since been deleted falls back
    # instead of raising InvalidOptionValue.
    sheet_labels = {f"{p.parent.name}  ({p.parent.parent.name})": p for p in sheets}
    annotation_names = [f.name for f in annotation_files]

    col_sheet, col_ann = st.columns(2)
    with col_sheet:
        # Newest first: the export just made is the one being reviewed. Labelled
        # by the export folder rather than the filename, which is always the same.
        sm.selectbox("Exported sheet", "cls_review_sheet", options=list(sheet_labels))
    with col_ann:
        sm.selectbox("Append corrections to", "cls_review_annotations", options=annotation_names)

    sm.checkbox(
        "Enable 'open in napari' (needs the image and mask sources above)",
        "cls_review_napari",
        default=bool(image_dirs and mask_dirs),
        help=(
            "Opens the selected object as a 3D volume with every other mask hidden. "
            "Reviewing itself needs neither the raw data nor a GPU."
        ),
    )

    chosen_sheet = sm.get("cls_review_sheet") or next(iter(sheet_labels))
    chosen_annotations = sm.get("cls_review_annotations") or annotation_names[0]
    enable_napari = bool(sm.get("cls_review_napari"))

    if st.button("Launch Sheet Reviewer", key="cls_launch_reviewer"):
        index_csv = sheet_labels[chosen_sheet]
        annotations_file = annotations_dir / chosen_annotations
        raw_dir = image_dirs[0] if (enable_napari and image_dirs) else None
        mask_dir = mask_dirs[0] if (enable_napari and mask_dirs) else None
        cmd = build_reviewer_command(
            index_csv,
            annotations_file,
            raw_dir=raw_dir,
            mask_dir=mask_dir,
            # The canonical parameter names, the same ones the annotator
            # launcher above reads. cls_voxel_z / cls_voxel_xy were invented
            # synonyms that exist nowhere else, so they always fell back to the
            # defaults and the reviewer scaled every scene wrong.
            voxel_z=_parse_voxel(get_param(params or get_params(), "voxel_z_um", None), 0.5),
            voxel_xy=_parse_voxel(get_param(params or get_params(), "voxel_xy_um", None), 0.16),
        )
        from bfs2.utils.logging_setup import open_new_log_file

        log_file = None
        log_handle = None
        try:
            log_file, log_handle = open_new_log_file(project_root / "logs", "sheet_review_launch_")
        except Exception:  # noqa: BLE001 - a missing log must not block the launch
            pass

        try:
            launch_reviewer(cmd, log_file=log_handle)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to launch the sheet reviewer: {exc}")
            st.code(" ".join(cmd), language="bash")
            return
        finally:
            # The child inherited its own copy of the descriptor; this handle is
            # the parent's and would otherwise hold the file open for the session.
            if log_handle is not None:
                log_handle.close()

        st.success(f"Launched the reviewer on {index_csv.parent.name}")
        st.info(f"Corrections will be written to a new timestamped copy of {chosen_annotations}")
        if log_file is not None:
            st.info(f"Launch log: {log_file}")
        if not (raw_dir and mask_dir):
            st.caption("'Open in napari' is disabled: pick image and mask sources above and re-launch.")


def render_training_data_tab(params: dict, project_root: Path):
    """Render training data loading tab."""
    section("Training Data")

    _render_catalog_pool_panel(project_root)

    col1, col2 = st.columns(2)

    with col1:
        # Features file - check both new and legacy locations
        features_dir = project_root / "features"
        features_legacy = project_root / "FEATURES"

        feature_files = []
        if features_dir.exists():
            feature_files.extend(list(features_dir.glob("*.csv")))
            feature_files.extend(list(features_dir.glob("*.parquet")))
        if features_legacy.exists():
            feature_files.extend(list(features_legacy.glob("*.csv")))

        if feature_files:
            feature_file_options = [f.name for f in feature_files]
            selected_feature_file = st.selectbox(
                "Features File",
                options=feature_file_options,
                key="cls_features_file",
                help="Select the features file from feature extraction",
            )
            # Determine the full path
            for f in feature_files:
                if f.name == selected_feature_file:
                    features_path = f
                    break
            # Only set cls_features_path from this selectbox if the catalog pool
            # hasn't already set it. The pool panel takes precedence.
            if not get_state("cls_features_pool_active", False):
                set_state("cls_features_path", str(features_path))
            set_param("cls_features_file", selected_feature_file, save=True)
        else:
            st.warning("No feature files found. Run feature extraction first.")
            if not get_state("cls_features_pool_active", False):
                set_state("cls_features_path", None)

    with col2:
        annotations_dir = project_root / "annotations"
        annotations_dir.mkdir(exist_ok=True)

        # Newest first, across both formats — Save writes a .json and a .csv,
        # so a plain glob-concat would list every json before any csv
        # regardless of age.
        annotation_files = sorted(
            [*annotations_dir.glob("*.json"), *annotations_dir.glob("*.csv")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if annotation_files:
            annotation_file_options = [f.name for f in annotation_files]
            _prune_stale_selection("cls_annotations_file", annotation_file_options)
            selected_annotation = st.selectbox(
                "Annotations File",
                options=annotation_file_options,
                key="cls_annotations_file",
                help="Select annotations created via the Launch Annotator tab",
            )
            annotations_path = annotations_dir / selected_annotation
            set_state("cls_annotations_path", str(annotations_path))
            set_param("cls_annotations_file", selected_annotation, save=True)
        else:
            st.warning("No annotation files found. Use the Launch Annotator tab to annotate cells first.")
            set_state("cls_annotations_path", None)

    # Show debug info
    features_path = get_state("cls_features_path")
    annotations_path = get_state("cls_annotations_path")

    if features_path:
        # Gated behind a button: previously the read ran on every rerun
        # because Streamlit executes code inside `st.expander(...)` even
        # when the expander is collapsed, making unrelated toggles on the
        # page (e.g. Template Source) re-read the entire features file.
        if st.button("Show / Hide Sample Data", key="cls_toggle_sample_data") or pressed_by_assistant(
            "cls_toggle_sample_data"
        ):
            set_state("cls_sample_data_visible", not bool(get_state("cls_sample_data_visible", False)))
        if bool(get_state("cls_sample_data_visible", False)):
            try:
                n_rows, columns, head_df = _load_features_preview(features_path, _file_mtime(features_path))
                st.write(f"**Features:** {n_rows} rows, {len(columns)} columns")
                st.write("**Sample columns:**", list(columns[:10]))
                st.dataframe(head_df)
            except Exception as e:
                st.error(f"Could not load features: {e}")


def render_train_model_tab(params: dict, project_root: Path, cuml_available: bool, available_classifiers: dict):
    """Render model training tab."""
    section("Model Configuration")

    # Build classifier options
    classifier_options = []
    if cuml_available:
        classifier_options.append("gpu_random_forest")
    classifier_options.extend(list(available_classifiers.keys()))

    if not classifier_options:
        st.error("No classifiers available. Install sklearn: pip install scikit-learn")
        return

    col1, col2, col3 = st.columns(3)

    with col1:
        sm.selectbox(
            "Model Type",
            "cls_model_type",
            options=classifier_options,
            default=classifier_options[0],
            help="Select classifier algorithm",
        )

    with col2:
        sm.number_input(
            "Cross-Validation Folds",
            "cls_cv_folds",
            default=5,
            min_value=2,
            max_value=20,
            help="Number of folds for cross-validation (used for realistic performance estimates)",
        )

    with col3:
        sm.selectbox(
            "Feature Normalization",
            "cls_normalize",
            options=["none", "standard", "robust", "minmax"],
            default="standard",
            help="Feature normalization method (standard recommended)",
        )

    # Feature Selection Options (like CellProfiler Analyst)
    st.divider()
    section("Feature Selection")
    st.caption("Train on top N most important features (requires initial training to determine importance)")

    col_fs1, col_fs2, col_fs3 = st.columns([1, 1, 1])

    with col_fs1:
        sm.checkbox(
            "Use Top Features Only",
            "cls_use_top_features",
            default=False,
            help="Train using only the most important features (reduces overfitting)",
        )

    with col_fs2:
        sm.number_input(
            "Number of Top Features",
            "cls_n_top_features",
            default=50,
            min_value=5,
            max_value=500,
            disabled=not sm.get("cls_use_top_features"),
            help="Number of most important features to use for training",
        )

    with col_fs3:
        compute_curve_button = st.button(
            "Compute Feature Curve",
            key="cls_compute_feature_curve",
            help="Compute CV accuracy vs number of features to find optimal feature count",
        ) or pressed_by_assistant("cls_compute_feature_curve")

    # Class weight balancing
    sm.checkbox(
        "Use Balanced Class Weights",
        "cls_use_balanced_weights",
        default=False,
        help="Apply class_weight='balanced' to handle imbalanced classes. "
        "Recommended when some classes have far fewer samples than others.",
    )

    # Forest leaf size. The default of 1 is not a tuned value: larger leaves trade false positives for
    # recall, so the choice depends on how many false positives the user can accept.
    from bfs2.classification.classifier_trainer import LEAF_GUIDANCE, supports_min_samples_leaf

    leaf_supported = supports_min_samples_leaf(sm.get("cls_model_type"))
    col_leaf1, col_leaf2 = st.columns(2)
    with col_leaf1:
        sm.number_input(
            "Min samples per leaf",
            "cls_min_samples_leaf",
            default=1,
            min_value=1,
            max_value=100,
            disabled=not leaf_supported,
            help=LEAF_GUIDANCE if leaf_supported else "This classifier has no leaf-size setting.",
        )
    with col_leaf2:
        sm.checkbox(
            "Compare leaf sizes after training",
            "cls_compare_leaf_sizes",
            default=False,
            disabled=not leaf_supported,
            help="Scores leaf sizes 1-20 on held-out scenes and saves leaf_comparison.csv in the report "
            "folder. Adds roughly seven cross-validation runs to training time.",
        )
    st.divider()
    section("Feature Families")
    st.caption(
        "Train on a union of column families: `gpu` (BFS GPU basics, gpu_*), `cp` (CellProfiler, cp_*), `emb` "
        "(every embedding model, emb_*) or one model's embeddings (`emb:<model>`). Empty = every feature column, "
        "which sweeps embeddings in with the measurements."
    )
    sm.multiselect(
        "Feature families",
        "cls_feature_families",
        options=feature_family_options(get_state("cls_features_path"), get_param(params, "cls_feature_families", "")),
        default=[],
        help="Several picks are ONE union (the CSV row joins them with commas: `gpu,cp`). The same row drives "
        "`bfs batch` and `bfs classify --feature-families`, so a headless run trains on the same columns. "
        "A family with no column in the features file is refused at training time.",
    )

    # Show feature selection curve if requested
    model_type = sm.get("cls_model_type")
    cv_folds = sm.get("cls_cv_folds")
    normalize_method = sm.get("cls_normalize")
    use_top_features = sm.get("cls_use_top_features")
    n_top_features = sm.get("cls_n_top_features")
    use_balanced_weights = sm.get("cls_use_balanced_weights")
    min_samples_leaf = int(sm.get("cls_min_samples_leaf") or 1)
    compare_leaf_sizes = bool(sm.get("cls_compare_leaf_sizes"))
    feature_families = ",".join(parse_feature_families(sm.get("cls_feature_families")))

    if compute_curve_button:
        compute_and_show_feature_curve(
            params, project_root, model_type, cv_folds, normalize_method, feature_families=feature_families
        )

    # Show model description
    st.divider()
    if model_type == "gpu_random_forest":
        st.caption("GPU Random Forest - Fast GPU-accelerated classifier using cuML")
    elif model_type in available_classifiers:
        st.caption(f"{available_classifiers[model_type]['description']}")

    st.divider()
    section("Train Classifier")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        train_button = run_bar("cls_train_button", run_label="Train Classifier").run

    with col2:
        evaluate_button = st.button(
            "Evaluate Model", key="cls_evaluate_button", help="Show ROC curves, confusion matrix, and detailed metrics"
        ) or pressed_by_assistant("cls_evaluate_button")

    with col3:
        generate_report = st.checkbox(
            "Generate Report",
            value=True,
            key="cls_generate_report",
            help="Generate HTML report with confusion matrix and feature importance",
        )

    with col4:
        add_timestamp_model = st.checkbox(
            "Add timestamp", value=True, key="cls_model_add_timestamp", help="Append datetime to model filename"
        )

    render_job_panel("classifier_training", project_root, label="classifier training")
    if train_button and active_job("classifier_training", project_root) is not None:
        st.warning("Classifier training is already running for this project; its progress is shown above.")
    elif train_button:
        # A new model makes the displayed evaluation stale; require an
        # explicit Evaluate click rather than showing the previous model's.
        set_state("cls_show_evaluation", False)
        run_training(
            params,
            project_root,
            model_type,
            cv_folds,
            normalize_method,
            generate_report,
            add_timestamp_model,
            cuml_available,
            use_top_features,
            n_top_features,
            use_balanced_weights,
            min_samples_leaf,
            compare_leaf_sizes,
            feature_families=feature_families,
        )

    # Streamlit reruns the whole script on every widget interaction, so
    # `if evaluate_button:` erased the results the moment the user touched
    # anything else — including the "Download ranked features" button directly
    # underneath them. Latch the intent instead of rendering off the click.
    if evaluate_button:
        set_state("cls_show_evaluation", True)
    if get_state("cls_show_evaluation"):
        show_evaluation_popup(project_root)


def show_evaluation_popup(project_root: Path):
    """Show evaluation metrics popup with ROC curves and confusion matrix, and save report."""
    # Check if we have a trained model in session state
    trainer = get_state("cls_trained_model")
    # The name of the model actually in session state. Defaulting to
    # "classifier" put every freshly-trained model's evaluation into
    # reports/classifier — a second folder beside the run's own
    # reports/<model_stem>, holding the same content under a name that
    # says nothing, and overwritten by the next model evaluated.
    model_name = str(get_state("cls_trained_model_name") or "") or "classifier"

    if trainer is None:
        # Try to load most recent model
        models_dir = project_root / "models"
        if models_dir.exists():
            model_files = sorted(models_dir.glob("*.pkl"), key=lambda x: x.stat().st_mtime, reverse=True)
            if model_files:
                try:
                    from bfs2.classification import ClassifierTrainer

                    trainer = ClassifierTrainer.load(model_files[0])
                    model_name = model_files[0].stem
                    st.info(f"Loaded model: {model_files[0].name}")
                except Exception as e:
                    st.error(f"Failed to load model: {e}")
                    return

    if trainer is None or trainer.training_result is None:
        st.warning("No trained model found. Train a classifier first.")
        return

    result = trainer.training_result

    # Save evaluation report
    reports_dir = project_root / "reports" / model_name
    reports_dir.mkdir(parents=True, exist_ok=True)

    try:
        from bfs2.classification import ReportGenerator

        generator = ReportGenerator()
        report = generator.generate(result)
        report.save(reports_dir, prefix="evaluation")
        st.success(f"Evaluation report saved to: {reports_dir}")
    except Exception as e:
        st.warning(f"Could not save report: {e}")

    # Create evaluation display in an expander
    with st.expander("Model Evaluation", expanded=True):
        # Summary metrics
        subsection("Performance Summary")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{result.accuracy:.1%}")
        with col2:
            st.metric("Balanced Accuracy", f"{result.balanced_accuracy:.1%}")
        with col3:
            if result.cv_scores is not None:
                st.metric("CV Accuracy", f"{result.cv_scores.mean():.1%} ± {result.cv_scores.std():.1%}")
        with col4:
            if result.roc_auc and "macro_avg" in result.roc_auc:
                st.metric("ROC AUC (Macro)", f"{result.roc_auc['macro_avg']:.3f}")

        st.markdown("---")

        # Two column layout for confusion matrix and ROC curves
        media_size("cls_eval")
        col_cm, col_roc = st.columns(2)

        with col_cm:
            subsection("Confusion Matrix")
            try:
                import numpy as np

                cm = np.array(result.confusion_matrix)
                class_names = result.class_names

                # Create confusion matrix as a DataFrame for display
                cm_df = pd.DataFrame(
                    cm, index=[f"True: {c}" for c in class_names], columns=[f"Pred: {c}" for c in class_names]
                )
                st.dataframe(cm_df, width="stretch")

                # Try to create a heatmap plot
                try:
                    import matplotlib.pyplot as plt
                    import seaborn as sns

                    fig, ax = plt.subplots(figsize=(8, 6))
                    sns.heatmap(
                        cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax
                    )
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("True")
                    ax.set_title("Confusion Matrix")
                    plt.tight_layout()
                    _apply_figure_theme(fig, _theme_type())
                    with media_frame("cls_eval_cm", size_key="cls_eval"):
                        st.pyplot(fig)
                    plt.close()
                except ImportError:
                    st.caption("Install matplotlib and seaborn for heatmap visualization")
            except Exception as e:
                st.error(f"Error displaying confusion matrix: {e}")

        with col_roc:
            subsection("ROC Curves")
            roc_data = trainer.get_roc_curve_data()

            if roc_data:
                try:
                    import matplotlib.pyplot as plt

                    theme_type = _theme_type()
                    fig, ax = plt.subplots(figsize=(8, 6))

                    # Plot ROC curve for each class
                    colors = plt.cm.Set1(range(len(roc_data)))
                    for i, (cls_name, data) in enumerate(roc_data.items()):
                        ax.plot(
                            data["fpr"],
                            data["tpr"],
                            color=colors[i % len(colors)],
                            lw=2,
                            label=f"{cls_name} (AUC = {data['auc']:.3f})",
                        )

                    # Diagonal line
                    ax.plot([0, 1], [0, 1], "--", color=_FIGURE_INK[theme_type], lw=1, label="Random (AUC = 0.5)")
                    ax.set_xlim([0.0, 1.0])
                    ax.set_ylim([0.0, 1.05])
                    ax.set_xlabel("False Positive Rate")
                    ax.set_ylabel("True Positive Rate")
                    ax.set_title("ROC Curves (One-vs-Rest)")
                    ax.legend(loc="lower right", fontsize=8)
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    _apply_figure_theme(fig, theme_type)
                    with media_frame("cls_eval_roc", size_key="cls_eval"):
                        st.pyplot(fig)
                    plt.close()
                except ImportError:
                    st.caption("Install matplotlib for ROC curve visualization")
                    # Show AUC values as table instead
                    auc_df = pd.DataFrame([{"Class": cls, "AUC": data["auc"]} for cls, data in roc_data.items()])
                    st.dataframe(auc_df, hide_index=True)
            else:
                st.info("ROC curves not available (requires cross-validated probabilities)")

        st.markdown("---")

        # Per-class metrics table
        subsection("Per-Class Metrics")
        n_classes = min(
            len(result.class_names) if result.class_names else 0,
            len(result.precision) if result.precision is not None else 0,
        )
        if n_classes > 0:
            metrics_data = []
            for i in range(n_classes):
                row = {
                    "Class": result.class_names[i],
                    "Precision": f"{result.precision[i]:.3f}",
                    "Recall": f"{result.recall[i]:.3f}",
                    "F1 Score": f"{result.f1[i]:.3f}",
                }
                if result.roc_auc and result.class_names[i] in result.roc_auc:
                    row["AUC"] = f"{result.roc_auc[result.class_names[i]]:.3f}"
                metrics_data.append(row)

            metrics_df = pd.DataFrame(metrics_data)
            st.dataframe(metrics_df, hide_index=True, width="stretch")

        # Feature importance
        st.markdown("---")
        subsection("Feature Importances")
        importance_df = trainer.get_feature_importance_df()
        if importance_df is not None:
            # The chart stays capped — 50+ bars is unreadable — but the table
            # below it shows every feature the model was trained on. Capping
            # both at 20 meant training with "top 50" displayed 20, with
            # nothing saying the list was cut short.
            chart_n = min(20, len(importance_df))
            top_features = importance_df.head(chart_n)

            # Bar chart
            try:
                st.bar_chart(data=top_features.set_index("feature")["importance"], width="stretch")
                if len(importance_df) > chart_n:
                    st.caption(f"Chart shows the top {chart_n} of {len(importance_df)} features; full list below.")
            except Exception:
                pass

            # Every feature the model was trained on, not the chart's top 20.
            st.dataframe(importance_df, hide_index=True, width="stretch")
            st.download_button(
                "Download ranked features (CSV)",
                data=importance_df.to_csv(index=False).encode(),
                file_name="feature_importance.csv",
                mime="text/csv",
                key="cls_eval_feature_importance_csv",
            )
        else:
            st.info("Feature importances not available for this model type")


def render_predict_tab(params: dict, project_root: Path):
    """Render prediction tab."""
    section("Apply Predictions")

    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)

    # Project-local trained models + bundled classifiers from classification_model_dir,
    # plus the saved CSV path and any path the user just typed into the selector.
    local_files = list(models_dir.glob("*.pkl")) + list(models_dir.glob("*.joblib"))
    bundled_dir = get_param(params, "classification_model_dir", "models/classification")
    raw_options = build_classification_model_options(
        local_files,
        list_classification_models(bundled_dir),
        saved_value=str(get_param(params, "cls_model_file", "") or ""),
        session_value=str(get_state("cls_model_file", "") or ""),
    )
    option_values = [v for _, v in raw_options]
    option_labels = {v: lbl for lbl, v in raw_options}

    # Raw del (not reset_state): breaking Streamlit's widget cache for a no-longer-valid
    # option requires the key to be absent, and reset_state only rewrites AppState fields.
    if "cls_model_file" in st.session_state and st.session_state["cls_model_file"] not in option_values:
        del st.session_state["cls_model_file"]

    selected_model = st.selectbox(
        "Trained Model",
        options=option_values,
        index=None,
        format_func=lambda v: option_labels.get(v, v),
        key="cls_model_file",
        accept_new_options=True,
        placeholder="Select a model or type the path to a .pkl file",
        help=(
            "Select a project-trained model or a bundled classifier from "
            "classification_model_dir, or type/paste the path to any .pkl file."
        ),
    )

    if selected_model:
        model_path = Path(selected_model)
        set_param("cls_model_file", selected_model, save=True)
    else:
        model_path = None
        # index=None so a project with discovered models does not silently adopt the
        # first one. Mirror the empty selection into the CSV: a stale cls_model_file
        # would make a headless `bfs batch` classify reuse a model nobody picked.
        set_param("cls_model_file", "", save=True)
        st.caption("No model selected. Train a classifier, import one, or type a model path above.")

    col1, col2 = st.columns(2)

    with col1:
        sm.slider(
            "Minimum Confidence",
            "cls_min_confidence",
            default=0.5,
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            help="Predictions below this threshold are marked as 'uncertain'",
        )

    with col2:
        predict_button = run_bar("cls_predict_button", run_label="Predict All Cells").run

    render_job_panel("classifier_prediction", project_root, label="batch prediction")
    if predict_button and active_job("classifier_prediction", project_root) is not None:
        st.warning("Batch prediction is already running for this project; its progress is shown above.")
    elif predict_button:
        model_error = classification_model_error(model_path)
        if model_error:
            st.error(model_error)
        else:
            run_prediction(params, project_root, model_path, sm.get("cls_min_confidence"))


def render_model_management_tab(params: dict, project_root: Path):
    """Render model export/import tab."""
    section("Model Management")
    st.caption("Export trained models for reuse or import models from other projects")

    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)

    col_save, col_load = st.columns(2)

    with col_save:
        subsection("Export Model")
        model_files_export = list(models_dir.glob("*.pkl")) + list(models_dir.glob("*.joblib"))

        if model_files_export:
            export_options = [f.name for f in model_files_export]
            model_to_export = st.selectbox(
                "Select Model to Export",
                options=export_options,
                key="cls_export_model_select",
                help="Choose a trained model to export",
            )

            export_path = models_dir / model_to_export
            if export_path.exists():
                # Read once and cache by (path, mtime); previously the
                # whole pickle was read into memory on every page rerun,
                # which made unrelated widget toggles slow.
                model_bytes = _read_model_bytes(str(export_path), _file_mtime(str(export_path)))
                st.download_button(
                    label="Download Model File",
                    data=model_bytes,
                    file_name=model_to_export,
                    mime="application/octet-stream",
                    key="cls_download_model",
                )
        else:
            st.info("No trained models available to export.")

    with col_load:
        subsection("Import Model")
        uploaded_model = st.file_uploader(
            "Upload Model File (.pkl or .joblib)",
            type=["pkl", "joblib"],
            key="cls_import_model_upload",
            help="Upload a previously exported classifier model",
        )

        if uploaded_model is not None:
            import_name = st.text_input(
                "Save As",
                value=uploaded_model.name,
                key="cls_import_model_name",
                help="Name for the imported model file",
            )

            if st.button("Import Model", key="cls_import_model"):
                try:
                    import_path = models_dir / import_name
                    with open(import_path, "wb") as f:
                        f.write(uploaded_model.getbuffer())
                    st.success(f"Model imported successfully: {import_path.name}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to import model: {e}")

    # Save classification settings
    st.divider()
    if st.button("Save Classification Settings", key="cls_save_settings") or pressed_by_assistant("cls_save_settings"):
        cls_settings = {
            # Training settings
            "cls_model_type": get_param(params, "cls_model_type", "random_forest"),
            "cls_cv_folds": str(get_param(params, "cls_cv_folds", 5)),
            "cls_normalize": get_param(params, "cls_normalize", "standard"),
            "cls_custom_classes": get_param(params, "cls_custom_classes", ""),
            "cls_use_top_features": str(get_param(params, "cls_use_top_features", False)),
            "cls_n_top_features": str(get_param(params, "cls_n_top_features", 50)),
            # Prediction settings (needed for CLI/headless mode)
            "cls_min_confidence": str(get_param(params, "cls_min_confidence", 0.5)),
            "cls_model_file": get_param(params, "cls_model_file", ""),
            "cls_features_file": get_param(params, "cls_features_file", ""),
            "cls_annotations_file": get_param(params, "cls_annotations_file", ""),
        }
        for key, value in cls_settings.items():
            set_param(key, value, save=True)
        st.success("Classification settings saved")


def feature_family_options(features_path: str | None, stored: object = "") -> list[str]:
    """Multiselect options for ``cls_feature_families``: the three base families, one ``emb:<model>``
    per embedding model with columns in the features file, and whatever the CSV already names (so a
    saved selection the current file lacks is shown rather than silently dropped)."""
    options = list(FEATURE_FAMILIES)
    if features_path and Path(features_path).exists():
        try:
            columns = _feature_table_columns(features_path, _file_mtime(features_path))
        except Exception as exc:  # noqa: BLE001 -- an unreadable header must not take the Train tab down
            logging.getLogger(__name__).warning("Could not read %s for its feature families: %s", features_path, exc)
        else:
            options += [f for f in embedding_model_families(columns) if f not in options]
    options += [f for f in parse_feature_families(stored if isinstance(stored, str | list) else "") if f not in options]
    return options


# ==================== BENCHMARK TAB ====================


@dataclass(frozen=True)
class BenchmarkInputs:
    """Everything ``run_classifier_benchmark`` needs, resolved from the Benchmark tab's params."""

    annotations: Path
    features: Path
    feature_sets: tuple[str, ...]
    extra_tables: tuple[Path, ...]
    gold_model: Path | None
    model_type: str
    folds: int
    repeats: int
    seed: int
    merge_classes: str | None
    out_dir: Path


def _project_path(value: str, project_root: Path) -> Path:
    path = Path(value.strip()).expanduser()
    return path if path.is_absolute() else project_root / path


def benchmark_inputs(
    params: dict, project_root: Path, features_path: str | None, annotations_path: str | None
) -> BenchmarkInputs:
    """Resolve the ``cls_bench_*`` rows (and the Training Data tab's files) into benchmark inputs.

    Relative paths are under the project root. Raises ``ValueError`` naming what is missing, so the
    page can refuse before a job starts instead of failing a minute into the folds.
    """
    if not features_path or not Path(features_path).exists():
        raise ValueError("Pick a features file on the Training Data tab first.")
    if not annotations_path or not Path(annotations_path).exists():
        raise ValueError("Pick an annotations file on the Training Data tab first.")
    if Path(annotations_path).suffix.lower() != ".json":
        raise ValueError(
            f"The benchmark reads the annotation JSON, not {Path(annotations_path).name}; pick the .json "
            "saved next to it on the Training Data tab."
        )
    feature_sets = tuple(
        s.strip() for s in str(get_param(params, "cls_bench_feature_sets", "gpu+cp,gpu,cp")).split(",") if s.strip()
    )
    if not feature_sets:
        raise ValueError("Name at least one feature set (e.g. gpu+cp,gpu,cp).")
    extra_raw = str(get_param(params, "cls_bench_extra_tables", "") or "")
    # Commas as `bfs classifier-benchmark --extra_tables` takes them; semicolons too, for paths with commas.
    extra_tables = tuple(_project_path(p, project_root) for p in re.split(r"[;,]", extra_raw) if p.strip())
    missing = [str(p) for p in extra_tables if not p.exists()]
    if missing:
        raise ValueError(f"Extra table(s) not found: {missing}")
    gold_raw = str(get_param(params, "cls_bench_gold_model", "") or "").strip()
    gold_model = _project_path(gold_raw, project_root) if gold_raw else None
    if gold_model is not None and not gold_model.exists():
        raise ValueError(f"Gold model pickle not found: {gold_model}")
    if "gold" in {part.strip() for s in feature_sets for part in s.split("+")} and gold_model is None:
        raise ValueError("Feature set 'gold' needs a gold model pickle.")
    merge_raw = str(get_param(params, "cls_bench_merge_classes", "") or "").strip()
    out_root = _project_path(
        str(get_param(params, "cls_bench_output_dir", "reports/classifier_benchmark")), project_root
    )
    return BenchmarkInputs(
        annotations=Path(annotations_path),
        features=Path(features_path),
        feature_sets=feature_sets,
        extra_tables=extra_tables,
        gold_model=gold_model,
        model_type=str(get_param(params, "cls_bench_model_type", "random_forest") or "random_forest"),
        folds=int(float(get_param(params, "cls_bench_folds", 5.0))),
        repeats=int(float(get_param(params, "cls_bench_repeats", 5.0))),
        seed=int(float(get_param(params, "cls_bench_seed", 0.0))),
        merge_classes=merge_raw or None,
        # One folder per run, so a re-run never overwrites the tables a report cites.
        out_dir=out_root / datetime.now().strftime("%Y%m%d_%H%M%S"),
    )


def _project_model_pickles(project_root: Path) -> list[str]:
    """Classifier pickles under ``<project>/models``, as project-relative paths, newest first."""
    models_dir = project_root / "models"
    if not models_dir.exists():
        return []
    found = sorted(models_dir.rglob("*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.relative_to(project_root).as_posix() for p in found]


def render_benchmark_tab(params: dict, project_root: Path, available_classifiers: dict):
    """Head-to-head feature-set benchmark (``bfs classifier-benchmark``) as a background job."""
    section("Classifier Benchmark")
    st.caption(
        "Score feature sets against each other on identical scene-grouped folds: every set sees the same "
        "folds and the same objects, so the paired differences in `pairwise.csv` are the real comparison. "
        "Each set is scored by the primary model, a logistic-regression linear probe and a kNN (k=10, cosine). "
        "Same engine as `bfs classifier-benchmark`."
    )

    features_path = get_state("cls_features_path")
    annotations_path = get_state("cls_annotations_path")
    if features_path and annotations_path:
        st.caption(
            f"Annotations `{Path(annotations_path).name}` and features `{Path(features_path).name}` "
            "(from the Training Data tab)."
        )
    else:
        st.info("Pick the annotations and features files on the Training Data tab first.")

    families_present: list[str] = []
    if features_path and Path(features_path).exists():
        families_present = [f for f in feature_family_options(features_path) if f not in FEATURE_FAMILIES]

    sm.text_input(
        "Feature sets",
        "cls_bench_feature_sets",
        default="gpu+cp,gpu,cp",
        help="Sets to compare, separated by commas; `+` joins families into ONE set (unlike the Train Model "
        "picker, where a comma is a union). Families: gpu, cp, emb, emb:<model>, all, gold (the gold pickle's "
        "own features). Example: gpu+cp,gpu,emb:celldino3d_mitotic_v1,gold."
        + (f" Embedding models in the features file: {', '.join(families_present)}." if families_present else ""),
    )
    sm.text_input(
        "Extra tables",
        "cls_bench_extra_tables",
        default="",
        help="CSV/parquet tables keyed (scene_id, timepoint, object_id) joined onto the features before "
        "scoring, e.g. an embeddings parquet cut to its emb_* columns; comma- or semicolon-separated, the "
        "same list as `bfs classifier-benchmark --extra_tables`. Relative paths are under the project root.",
    )

    pickles = _project_model_pickles(project_root)
    stored_gold = str(get_param(params, "cls_bench_gold_model", "") or "")
    if pickles:
        options = ["", *pickles]
        if stored_gold and stored_gold not in options:
            options.append(stored_gold)
        sm.selectbox(
            "Gold model pickle",
            "cls_bench_gold_model",
            options=options,
            default="",
            format_func=lambda v: v or "(none)",
            help="Supplies the 'gold' feature set (exactly the model's feature_names) and, when its model type "
            "matches the primary model, the hyperparameters. Pickles under the project's models/ folder.",
        )
    else:
        sm.text_input(
            "Gold model pickle",
            "cls_bench_gold_model",
            default="",
            help="Path to a classifier pickle saved by the Train Model tab (empty = no gold set).",
        )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        model_options = [k for k in available_classifiers if k != "knn"] or ["random_forest"]
        sm.selectbox(
            "Primary model",
            "cls_bench_model_type",
            options=model_options,
            default="random_forest" if "random_forest" in model_options else model_options[0],
            help="Scored for every set next to the linear probe and kNN; kNN itself is the probe.",
        )
    with col2:
        sm.number_input("Folds", "cls_bench_folds", default=5, min_value=2, max_value=20, step=1)
    with col3:
        sm.number_input(
            "Repeats",
            "cls_bench_repeats",
            default=5,
            min_value=1,
            max_value=50,
            step=1,
            help="Folds are redrawn per repeat with seed + repeat; the CIs account for the re-splits.",
        )
    with col4:
        sm.number_input("Seed", "cls_bench_seed", default=0, min_value=0, max_value=1_000_000, step=1)

    col5, col6 = st.columns(2)
    with col5:
        sm.text_input(
            "Merge classes",
            "cls_bench_merge_classes",
            default="",
            help="Empty scores the annotated classes as they are; `default` folds the mitotic stages into "
            "interphase / mitotic / apoptotic; or `class=coarse,...` for your own scheme.",
        )
    with col6:
        sm.text_input(
            "Output folder",
            "cls_bench_output_dir",
            default="reports/classifier_benchmark",
            help="Each run writes its tables, plots and report.md into a timestamped subfolder here "
            "(relative = under the project root).",
        )

    bar = run_bar("cls_bench_run", run_label="Run Benchmark")
    render_job_panel("classifier_benchmark", project_root, label="classifier benchmark", stoppable=False)
    if bar.run and active_job("classifier_benchmark", project_root) is not None:
        st.warning("A classifier benchmark is already running for this project; its progress is shown above.")
    elif bar.run:
        try:
            inputs = benchmark_inputs(get_params(), project_root, features_path, annotations_path)
        except ValueError as exc:
            st.error(str(exc))
        else:
            run_benchmark(project_root, inputs)


def run_benchmark(project_root: Path, inputs: BenchmarkInputs) -> None:
    """Start the benchmark as the project's ``classifier_benchmark`` job."""

    def _benchmark_worker(job: JobState) -> dict:
        return _run_benchmark(job, inputs)

    start_or_attach(
        "classifier_benchmark",
        Path(project_root),
        _benchmark_worker,
        on_complete=None,
        render_summary=_render_benchmark_summary,
        label="classifier benchmark",
    )


class _JobLogHandler(logging.Handler):
    """Forwards the benchmark module's log lines to the job, so the page shows the set being scored.

    The benchmark logger is shared, and two projects can benchmark at once, so each handler keeps
    to the records emitted on its own job thread.
    """

    def __init__(self, job: JobState) -> None:
        super().__init__(logging.INFO)
        self.job = job
        self.thread_id = threading.get_ident()

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self.thread_id:
            return
        self.job.log("warning" if record.levelno >= logging.WARNING else "info", record.getMessage())


def _run_benchmark(job: JobState, inputs: BenchmarkInputs) -> dict:
    """Run the benchmark. Runs on the job thread: no Streamlit calls in here."""
    from bfs2.classification.benchmark import run_classifier_benchmark

    n_fits = len(inputs.feature_sets) * inputs.folds * inputs.repeats * 3
    job.update(
        total=1,
        completed=0,
        current=f"Benchmarking {len(inputs.feature_sets)} feature set(s): {inputs.folds} folds x "
        f"{inputs.repeats} repeats, {n_fits} model fits...",
    )
    bench_log = logging.getLogger("bfs2.classification.benchmark")
    handler = _JobLogHandler(job)
    bench_log.addHandler(handler)
    try:
        result = run_classifier_benchmark(
            inputs.annotations,
            inputs.features,
            feature_sets=list(inputs.feature_sets),
            model_type=inputs.model_type,
            folds=inputs.folds,
            repeats=inputs.repeats,
            seed=inputs.seed,
            extra_tables=list(inputs.extra_tables),
            merge_classes=inputs.merge_classes,
            out_dir=inputs.out_dir,
            gold_model=inputs.gold_model,
        )
    finally:
        bench_log.removeHandler(handler)
    job.update(completed=1, current=f"Benchmark written to {result.out_dir}")
    return {
        "ok": True,
        "out_dir": str(result.out_dir),
        "files": [str(p) for p in result.files],
        "n_objects": result.n_objects,
        "n_scenes": result.n_scenes,
        "n_unmatched_annotations": result.n_unmatched_annotations,
        "feature_sets": {name: len(cols) for name, cols in result.feature_sets.items()},
        "class_names": list(result.class_names),
        "model_type": inputs.model_type,
    }


def benchmark_headline(summary: pd.DataFrame, metric: str = "balanced_accuracy") -> pd.DataFrame:
    """``summary.csv`` pivoted to one row per feature set and one ``mean ± sd [ci]`` cell per model."""
    rows = summary[summary["metric"] == metric]
    table = rows.pivot(index="feature_set", columns="model", values=["mean", "sd", "ci_low", "ci_high"])
    out = pd.DataFrame(index=table.index)
    for model in rows["model"].unique():
        out[model] = [
            f"{m:.3f} ± {s:.3f} [{lo:.3f}, {hi:.3f}]"
            for m, s, lo, hi in zip(
                table[("mean", model)],
                table[("sd", model)],
                table[("ci_low", model)],
                table[("ci_high", model)],
                strict=True,
            )
        ]
    # Keep the sets in the order they were benchmarked, not alphabetical.
    return out.reindex(list(dict.fromkeys(rows["feature_set"])))


def _render_benchmark_summary(job: JobState) -> None:
    r = job.result
    if job.status != "completed" or not r.get("ok"):
        st.error(r.get("error") or job.error or "Benchmark failed")
        return
    out_dir = Path(r["out_dir"])
    sets = ", ".join(f"{name} ({n})" for name, n in r.get("feature_sets", {}).items())
    st.success(
        f"Benchmarked {r['n_objects']} objects over {r['n_scenes']} scenes "
        f"({r['n_unmatched_annotations']} annotations had no feature row). Sets (columns): {sets}."
    )
    summary_path, pairwise_path = out_dir / "summary.csv", out_dir / "pairwise.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        subsection("Balanced accuracy")
        st.caption("Mean ± sd over folds [95% CI of the mean, corrected resampled t]; the same folds for every set.")
        st.dataframe(benchmark_headline(summary, "balanced_accuracy"), width="stretch")
        for metric in ("accuracy", "macro_f1"):
            with st.expander(metric.replace("_", " ").capitalize()):
                st.dataframe(benchmark_headline(summary, metric), width="stretch")
        with st.expander("summary.csv (every metric, every fold count)"):
            st.dataframe(summary, hide_index=True, width="stretch")
    if pairwise_path.exists():
        pairwise = pd.read_csv(pairwise_path)
        if not pairwise.empty:
            subsection("Pairwise differences (a - b)")
            st.caption("Paired per-fold differences with corrected resampled-t CIs and p; McNemar on repeat 0.")
            shown = pairwise[pairwise["metric"] == "balanced_accuracy"][
                ["model", "set_a", "set_b", "mean_diff", "ci_low", "ci_high", "p_corrected_t", "mcnemar_p"]
            ]
            st.dataframe(shown, hide_index=True, width="stretch")
            with st.expander("pairwise.csv (every metric)"):
                st.dataframe(pairwise, hide_index=True, width="stretch")
    pngs = sorted(out_dir.glob("confusion_*.png"))
    if pngs:
        subsection("Confusion matrices")
        columns = st.columns(min(2, len(pngs)))
        for index, png in enumerate(pngs):
            with columns[index % len(columns)]:
                st.image(str(png), caption=png.stem.removeprefix("confusion_"), width="stretch")
    report = out_dir / "report.md"
    if report.exists():
        with st.expander("report.md"):
            st.markdown(report.read_text(encoding="utf-8"))
    st.success(f"Benchmark written to: {out_dir}")


# ==================== ACTION FUNCTIONS ====================


def compute_and_show_feature_curve(
    params, project_root, model_type, cv_folds, normalize_method, feature_families: str = ""
):
    """Compute and display the feature selection curve (CV accuracy vs number of features)."""
    features_path = get_state("cls_features_path")
    annotations_path = get_state("cls_annotations_path")

    if features_path is None or not Path(features_path).exists():
        st.error("Please select a valid features file first")
        return

    if annotations_path is None or not Path(annotations_path).exists():
        st.error("Please select annotations first")
        return

    with st.spinner("Computing feature selection curve (this may take a few minutes)..."):
        try:
            from bfs2.classification import (
                CellAnnotationManager,
                ClassifierTrainer,
            )
            from bfs2.classification.feature_loader import StreamingFeatureLoader

            # Streamed: the table is read in row blocks, never whole.
            loader = StreamingFeatureLoader(features_path, feature_families=feature_families or None)

            # Apply normalization
            if normalize_method != "none":
                loader.normalize(method=normalize_method)

            # Load annotations
            if str(annotations_path).endswith(".csv"):
                ann_manager = CellAnnotationManager.load_csv(annotations_path)
            else:
                ann_manager = CellAnnotationManager.load(annotations_path)

            # Get training data
            X, y, sample_ids = loader.get_training_data(ann_manager)

            if len(X) == 0:
                st.error("No matching samples found between features and annotations")
                return

            class_names_filtered = loader.get_training_class_names()

            st.info(
                f"Computing CV accuracy for different feature counts ({len(loader.feature_columns)} total features)..."
            )

            # Create trainer and compute feature selection curve
            trainer = ClassifierTrainer(model_type=model_type)
            trainer.fit(
                X,
                y,
                class_names=class_names_filtered,
                feature_names=loader.feature_columns,
                cv_folds=cv_folds,
                groups=loader.last_training_groups,
            )

            # Progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()

            def progress_callback(current, total, message):
                progress_bar.progress(current / total)
                status_text.text(message)

            curve_data = trainer.compute_feature_selection_curve(
                X,
                y,
                cv_folds=cv_folds,
                progress_callback=progress_callback,
                groups=loader.last_training_groups,
            )

            progress_bar.empty()
            status_text.empty()

            if not curve_data["n_features"]:
                st.error("Failed to compute feature selection curve")
                return

            # Store curve data in session state
            set_state("cls_feature_curve_data", curve_data)

            # Display the curve
            st.success("Feature selection curve computed!")

            # Create plot
            try:
                import matplotlib.pyplot as plt
                import numpy as np

                theme_type = _theme_type()
                cv_color, balanced_color = _CURVE_COLORS[theme_type]
                fig, ax = plt.subplots(figsize=(10, 6))

                n_features = curve_data["n_features"]
                cv_mean = curve_data["cv_accuracy_mean"]
                cv_std = curve_data["cv_accuracy_std"]
                balanced_acc = curve_data["balanced_accuracy"]

                # Plot CV accuracy with error band
                ax.plot(n_features, cv_mean, "-o", color=cv_color, label="CV Accuracy", linewidth=2, markersize=6)
                ax.fill_between(
                    n_features,
                    [m - s for m, s in zip(cv_mean, cv_std, strict=False)],
                    [m + s for m, s in zip(cv_mean, cv_std, strict=False)],
                    alpha=0.2,
                    color=cv_color,
                )

                # Plot balanced accuracy
                ax.plot(
                    n_features,
                    balanced_acc,
                    "--s",
                    color=balanced_color,
                    label="Balanced Accuracy",
                    linewidth=2,
                    markersize=5,
                )

                # Find optimal point (elbow/saturation)
                max_acc_idx = np.argmax(cv_mean)
                optimal_n = n_features[max_acc_idx]
                optimal_acc = cv_mean[max_acc_idx]

                ax.axvline(
                    x=optimal_n,
                    color="red",
                    linestyle=":",
                    alpha=0.7,
                    label=f"Best: {optimal_n} features ({optimal_acc:.1%})",
                )
                ax.scatter([optimal_n], [optimal_acc], color="red", s=100, zorder=5)

                ax.set_xlabel("Number of Features (by importance ranking)", fontsize=11)
                ax.set_ylabel("Accuracy", fontsize=11)
                ax.set_title("Feature Selection Curve: CV Accuracy vs Number of Features", fontsize=12)
                ax.legend(loc="lower right")
                ax.grid(True, alpha=0.3)
                ax.set_ylim([0, 1.05])

                # Use log scale if range is large
                if max(n_features) > 100:
                    ax.set_xscale("log")

                plt.tight_layout()
                _apply_figure_theme(fig, theme_type)
                with media_frame("cls_feature_curve", size_key="cls_feature_curve"):
                    st.pyplot(fig)
                plt.close()

                # Show data table
                with st.expander("Feature Curve Data"):
                    curve_df = pd.DataFrame(
                        {
                            "N Features": n_features,
                            "CV Accuracy": [f"{v:.3f}" for v in cv_mean],
                            "CV Std": [f"{v:.3f}" for v in cv_std],
                            "Balanced Accuracy": [f"{v:.3f}" for v in balanced_acc],
                        }
                    )
                    st.dataframe(curve_df, hide_index=True)

                # Recommendation
                st.info(
                    f"**Recommendation**: Best CV accuracy ({optimal_acc:.1%}) achieved with **{optimal_n} features**. "
                    f"Consider using this as your 'Number of Top Features' setting."
                )

                # Save curve to file
                reports_dir = project_root / "reports"
                reports_dir.mkdir(exist_ok=True)
                curve_path = reports_dir / "feature_selection_curve.csv"
                pd.DataFrame(curve_data).to_csv(curve_path, index=False)
                st.caption(f"Curve data saved to: {curve_path}")

            except ImportError:
                st.warning("Install matplotlib for visualization")
                # Show as table only
                curve_df = pd.DataFrame(curve_data)
                st.dataframe(curve_df, hide_index=True)

        except Exception as e:
            st.error(f"Failed to compute feature curve: {e}")
            import traceback

            st.code(traceback.format_exc())


def run_training(
    params,
    project_root,
    model_type,
    cv_folds,
    normalize_method,
    generate_report,
    add_timestamp_model,
    cuml_available,
    use_top_features=False,
    n_top_features=50,
    use_balanced_weights=False,
    min_samples_leaf=1,
    compare_leaf_sizes=False,
    feature_families: str = "",
):
    """Execute model training (with optional feature selection) as a background job."""
    features_path = get_state("cls_features_path")
    annotations_path = get_state("cls_annotations_path")

    if features_path is None or not Path(features_path).exists():
        st.error("Please select a valid features file")
        return

    if annotations_path is None or not Path(annotations_path).exists():
        st.error("Please select or create annotations first. Use Napari to annotate cells.")
        return

    project_root = Path(project_root)

    def _training_worker(job: JobState) -> dict:
        return _train_classifier(
            job,
            features_path=str(features_path),
            annotations_path=str(annotations_path),
            project_root=project_root,
            model_type=model_type,
            cv_folds=cv_folds,
            normalize_method=normalize_method,
            generate_report=generate_report,
            add_timestamp_model=add_timestamp_model,
            cuml_available=cuml_available,
            use_top_features=use_top_features,
            n_top_features=n_top_features,
            use_balanced_weights=use_balanced_weights,
            min_samples_leaf=min_samples_leaf,
            compare_leaf_sizes=compare_leaf_sizes,
            feature_families=feature_families,
        )

    def _on_complete(job: JobState) -> None:
        r = job.result
        if job.status != "completed" or not r.get("ok"):
            return
        model_path = Path(r["model_path"])
        if r.get("trainer") is not None:
            # Store trainer in session state for evaluate button
            set_state("cls_trained_model", r["trainer"])
        set_state("cls_trained_model_name", model_path.stem)
        add_completed_stage("classification", save_to_csv=True)

    start_or_attach(
        "classifier_training",
        project_root,
        _training_worker,
        on_complete=_on_complete,
        render_summary=_render_training_summary,
        label="classifier training",
    )


def _stopped_result(notes: list[str]) -> dict:
    """What a worker returns when Stop was pressed at a phase boundary; ``_run`` files the job as stopped."""
    return {"ok": False, "stopped": True, "notes": notes}


def _train_classifier(
    job: JobState,
    *,
    features_path: str,
    annotations_path: str,
    project_root: Path,
    model_type: str,
    cv_folds: int,
    normalize_method: str,
    generate_report: bool,
    add_timestamp_model: bool,
    cuml_available: bool,
    use_top_features: bool,
    n_top_features: int,
    use_balanced_weights: bool,
    min_samples_leaf: int = 1,
    compare_leaf_sizes: bool = False,
    feature_families: str = "",
) -> dict:
    """Load, train, save. Runs on the job thread: no Streamlit calls in here.

    Everything the page used to print goes into the returned dict, which
    ``_render_training_summary`` draws and ``run_training``'s completion hook
    stores. An ``ImportError`` propagates so the job records it as a failure
    with its traceback.
    """
    from bfs2.classification import (
        CellAnnotationManager,
        ClassifierTrainer,
        LabelClassifier,
        ReportGenerator,
    )
    from bfs2.classification.feature_loader import StreamingFeatureLoader

    notes: list[str] = []
    warnings: list[str] = []
    job.update(total=4, completed=0, current="Loading features...")

    # Streamed: the table is read in row blocks and only the labelled rows are
    # kept, so a table of any length trains in bounded memory. cls_feature_families
    # narrows the columns to a union of families (embeddings alone, say).
    loader = StreamingFeatureLoader(features_path, feature_families=feature_families or None)
    notes.append(
        f"Loaded {len(loader)} samples with {len(loader.feature_columns)} features"
        + (f" (families: {feature_families})" if feature_families else "")
    )

    # Apply normalization
    if normalize_method != "none":
        loader.normalize(method=normalize_method)

    # Load annotations
    if annotations_path.endswith(".csv"):
        ann_manager = CellAnnotationManager.load_csv(annotations_path)
    else:
        ann_manager = CellAnnotationManager.load(annotations_path)

    notes.append(f"Loaded {len(ann_manager)} annotations")
    notes.append(f"Class distribution: {ann_manager.get_class_counts()}")

    # Get training data
    X, y, sample_ids = loader.get_training_data(ann_manager)

    if len(X) == 0:
        return {"ok": False, "error": "No matching samples found between features and annotations", "notes": notes}

    class_names_filtered = loader.get_training_class_names()
    if job.stop_requested:
        return _stopped_result(notes)
    job.update(completed=1, current="Training classifier...")

    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)
    if add_timestamp_model:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = models_dir / f"{model_type}_classifier_{timestamp}.pkl"
    else:
        model_path = models_dir / f"{model_type}_classifier.pkl"

    # Train classifier
    if model_type == "gpu_random_forest" and cuml_available:
        gpu_classifier = LabelClassifier(use_gpu=True, class_names=class_names_filtered)
        gpu_classifier.fit(X, y)
        y_pred = gpu_classifier.predict(X)

        # Calculate metrics
        import numpy as np
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            f1_score,
            precision_score,
            recall_score,
        )

        accuracy = accuracy_score(y, y_pred)
        balanced_acc = balanced_accuracy_score(y, y_pred)
        unique_labels = np.unique(np.concatenate([y, y_pred]))
        precision = precision_score(y, y_pred, labels=unique_labels, average=None, zero_division=0)
        recall = recall_score(y, y_pred, labels=unique_labels, average=None, zero_division=0)
        f1 = f1_score(y, y_pred, labels=unique_labels, average=None, zero_division=0)
        actual_class_names = [
            class_names_filtered[i] if i < len(class_names_filtered) else f"Class_{i}" for i in unique_labels
        ]
        per_class: list[dict[str, Any]] = [
            {"Class": c, "Precision": float(p), "Recall": float(r), "F1 Score": float(f)}
            for c, p, r, f in zip(actual_class_names, precision, recall, f1, strict=True)
        ]

        # Save scaler and feature columns so prediction works correctly
        gpu_classifier.scaler = loader.scaler
        gpu_classifier.normalize_method = normalize_method
        gpu_classifier._feature_columns = loader.feature_columns

        job.update(completed=3, current="Saving model...")
        gpu_classifier.save(model_path)
        job.update(completed=4, current="GPU training complete")
        return {
            "ok": True,
            "gpu": True,
            "notes": notes,
            "warnings": warnings,
            "metrics": {"accuracy": float(accuracy), "balanced_accuracy": float(balanced_acc)},
            "per_class": per_class,
            "model_path": str(model_path),
            "trainer": None,
        }

    # Use sklearn ClassifierTrainer
    import numpy as np

    # Build model_params with optional balanced class weights
    model_params = None
    if use_balanced_weights:
        from bfs2.classification.classifier_trainer import inject_balanced_class_weight

        model_params, balanced_info = inject_balanced_class_weight(model_type, None)
        notes.append(balanced_info or "Using balanced class weights to handle class imbalance")

    from bfs2.classification.classifier_trainer import supports_min_samples_leaf

    leaf_supported = supports_min_samples_leaf(model_type)
    if leaf_supported and min_samples_leaf > 1:
        model_params = {**(model_params or {}), "min_samples_leaf": int(min_samples_leaf)}
        notes.append(f"Random-forest min_samples_leaf = {int(min_samples_leaf)}")

    feature_names_to_use = loader.feature_columns
    X_train = X
    # Set when feature selection runs; the preliminary trainer is the
    # only one that ranked the rejected features.
    selection_ranker = None
    selected_feature_names = None
    top_features_table = None

    # Feature Selection: Train initial model to get importances, then retrain with top features
    if use_top_features and n_top_features < len(loader.feature_columns):
        job.update(current=f"Feature selection: training initial model to determine top {n_top_features} features...")
        notes.append(f"Feature selection: trained an initial model to determine the top {n_top_features} features")

        # Train preliminary model to get feature importances
        preliminary_trainer = ClassifierTrainer(model_type=model_type, model_params=model_params)
        preliminary_trainer.fit(
            X,
            y,
            class_names=class_names_filtered,
            feature_names=loader.feature_columns,
            cv_folds=cv_folds,
            groups=loader.last_training_groups,
        )

        # Get top features
        top_features = preliminary_trainer.get_top_features(n_top_features)
        notes.append(f"Selected top {len(top_features)} features by importance")
        importance_df = preliminary_trainer.get_feature_importance_df()
        if importance_df is not None:
            top_features_table = importance_df.head(n_top_features).to_dict(orient="records")

        # Keep the preliminary trainer: it ranked EVERY candidate
        # feature, so it is the only thing that can say what was
        # rejected and by how little. The final trainer never sees
        # the losers.
        selection_ranker = preliminary_trainer
        selected_feature_names = list(top_features)

        # Filter X to only use top features
        feature_indices = [loader.feature_columns.index(f) for f in top_features if f in loader.feature_columns]
        X_train = X[:, feature_indices]
        feature_names_to_use = top_features
        job.update(completed=2, current=f"Retraining with {len(feature_names_to_use)} selected features...")

    if job.stop_requested:
        return _stopped_result(notes)
    # Train final model
    trainer = ClassifierTrainer(model_type=model_type, model_params=model_params)
    result = trainer.fit(
        X_train,
        y,
        class_names=class_names_filtered,
        feature_names=feature_names_to_use,
        cv_folds=cv_folds,
        groups=loader.last_training_groups,
    )
    result.annotations_file = str(annotations_path)
    result.features_file = str(features_path)

    # Save scaler so prediction applies the same normalization.
    # When using top features, subset the scaler to match the
    # reduced feature set (the full scaler was fit on all features).
    if use_top_features and loader.scaler is not None and feature_names_to_use != loader.feature_columns:
        from sklearn.base import clone

        feature_indices = [loader.feature_columns.index(f) for f in feature_names_to_use if f in loader.feature_columns]
        subset_scaler = clone(loader.scaler)
        # Copy fitted state for the selected feature subset
        for attr in ("mean_", "scale_", "var_", "center_", "data_min_", "data_max_", "data_range_"):
            if hasattr(loader.scaler, attr):
                setattr(subset_scaler, attr, getattr(loader.scaler, attr)[feature_indices])
        if hasattr(loader.scaler, "n_features_in_"):
            subset_scaler.n_features_in_ = len(feature_indices)
        if hasattr(loader.scaler, "n_samples_seen_"):
            subset_scaler.n_samples_seen_ = loader.scaler.n_samples_seen_
        if hasattr(loader.scaler, "feature_names_in_"):
            subset_scaler.feature_names_in_ = np.array(feature_names_to_use)
        trainer.scaler = subset_scaler
    else:
        trainer.scaler = loader.scaler
    trainer.normalize_method = normalize_method

    metrics = {"accuracy": float(result.accuracy), "balanced_accuracy": float(result.balanced_accuracy)}
    if result.cv_scores is not None:
        metrics["cv_mean"] = float(result.cv_scores.mean())
        metrics["cv_std"] = float(result.cv_scores.std())
    if result.roc_auc and "macro_avg" in result.roc_auc:
        metrics["roc_auc_macro"] = float(result.roc_auc["macro_avg"])

    # Per-class metrics
    n_classes = min(
        len(result.class_names) if result.class_names else 0,
        len(result.precision) if result.precision is not None else 0,
        len(result.recall) if result.recall is not None else 0,
        len(result.f1) if result.f1 is not None else 0,
    )
    per_class = []
    for i in range(n_classes):
        row: dict[str, Any] = {
            "Class": result.class_names[i],
            "Precision": f"{result.precision[i]:.3f}",
            "Recall": f"{result.recall[i]:.3f}",
            "F1 Score": f"{result.f1[i]:.3f}",
        }
        if result.roc_auc:
            auc_val = result.roc_auc.get(result.class_names[i])
            row["AUC"] = f"{auc_val:.3f}" if auc_val else "N/A"
        per_class.append(row)

    leaf_table = None
    if compare_leaf_sizes and leaf_supported:
        job.update(current="Comparing leaf sizes on held-out scenes...")
        try:
            from bfs2.classification.classifier_trainer import compare_min_samples_leaf

            leaf_table = compare_min_samples_leaf(
                X_train,
                y,
                model_type=model_type,
                model_params={k: v for k, v in (model_params or {}).items() if k != "min_samples_leaf"},
                cv_folds=cv_folds,
                groups=loader.last_training_groups,
            )
        except Exception as e:  # noqa: BLE001 - the comparison is advisory; the trained model stands
            warnings.append(f"Leaf-size comparison failed: {e}")

    # Save model
    job.update(completed=3, current="Saving model...")
    trainer.save(model_path)

    # Ranked-feature export. The ranking was only ever in the
    # model pickle; the report summary and the GUI table both
    # stopped at 20 rows, so a model trained on the top 50 had no
    # artifact saying which 50. Export from the preliminary
    # trainer when selection ran — it ranked every candidate, so
    # the CSV also shows what was rejected and by how little.
    importance_csv_written: str | None = None
    try:
        importance_csv = model_path.with_name(f"{model_path.stem}_feature_importance.csv")
        written = (selection_ranker or trainer).export_feature_importance(
            importance_csv, selected_features=selected_feature_names
        )
        if written is not None:
            importance_csv_written = str(written)
    except Exception as e:  # noqa: BLE001 - never fail a completed training run over a side artifact
        warnings.append(f"Could not write the ranked-feature CSV: {e}")

    # Generate report
    report_dir: str | None = None
    report_files: list[str] = []
    if generate_report:
        job.update(current="Generating diagnostic report...")
        reports_dir = project_root / "reports" / model_path.stem
        reports_dir.mkdir(parents=True, exist_ok=True)
        try:
            generator = ReportGenerator()
            report = generator.generate(result, leaf_comparison=leaf_table)
            saved_files = report.save(reports_dir, prefix="report")
            report_dir = str(reports_dir)
            report_files = [f.name for f in saved_files]
        except Exception as e:  # noqa: BLE001 - the report is a side artifact
            warnings.append(f"Report generation failed: {e}")

    job.update(completed=4, current="Training complete")
    return {
        "ok": True,
        "gpu": False,
        "notes": notes,
        "warnings": warnings,
        "metrics": metrics,
        "per_class": per_class,
        "top_features": top_features_table,
        "n_top_features": n_top_features,
        "leaf_table": None if leaf_table is None else leaf_table.to_dict("records"),
        "chosen_leaf": int(min_samples_leaf) if leaf_supported else None,
        "model_path": str(model_path),
        "importance_csv": importance_csv_written,
        "report_dir": report_dir,
        "report_files": report_files,
        "trainer": trainer,
    }


def _render_training_summary(job: JobState) -> None:
    r = job.result
    for line in r.get("notes", []):
        st.write(line)
    if job.status == "stopped":
        st.warning("Training stopped by request")
        return
    if not r.get("ok"):
        st.error(r.get("error") or job.error or "Training failed")
        return
    metrics = r.get("metrics", {})
    if r.get("gpu"):
        st.success("GPU Training complete!")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Accuracy", f"{metrics.get('accuracy', 0):.1%}")
        with col2:
            st.metric("Balanced Accuracy", f"{metrics.get('balanced_accuracy', 0):.1%}")
    else:
        st.success("Training complete!")
        st.caption("Note: Metrics computed using cross-validated (out-of-fold) predictions for realistic estimates")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{metrics.get('accuracy', 0):.1%}")
        with col2:
            st.metric("Balanced Accuracy", f"{metrics.get('balanced_accuracy', 0):.1%}")
        with col3:
            if "cv_mean" in metrics:
                st.metric("CV Accuracy", f"{metrics['cv_mean']:.1%} ± {metrics['cv_std']:.1%}")
        with col4:
            if "roc_auc_macro" in metrics:
                st.metric("ROC AUC (Macro)", f"{metrics['roc_auc_macro']:.3f}")
    if r.get("per_class"):
        subsection("Per-Class Metrics")
        st.dataframe(pd.DataFrame(r["per_class"]), hide_index=True)
    if r.get("leaf_table"):
        from bfs2.classification.classifier_trainer import LEAF_GUIDANCE

        subsection("Minimum samples per leaf (held-out scenes)")
        st.caption(f"{LEAF_GUIDANCE} This run used {r.get('chosen_leaf')}.")
        st.dataframe(pd.DataFrame(r["leaf_table"]), hide_index=True)
    if r.get("top_features"):
        with st.expander("Top Features Selected"):
            st.dataframe(pd.DataFrame(r["top_features"]), hide_index=True)
    st.success(f"Model saved to: {r.get('model_path')}")
    if r.get("importance_csv"):
        st.success(f"Ranked features saved to: {r['importance_csv']}")
    if r.get("report_dir"):
        st.success(f"Report saved to: {r['report_dir']}")
        for name in r.get("report_files", []):
            st.write(f"  - {name}")
    for line in r.get("warnings", []):
        st.warning(line)


def _label_classifier_predictions(classifier, features_df, feature_names, id_col, min_confidence):
    """Predictions table for one block of rows from a LabelClassifier (GPU/cuML model).

    Produces the same DataFrame format as BatchClassifier.predict() so the
    display/save logic works unchanged.
    """
    import numpy as np

    class_names = classifier.class_names

    # Check for missing feature columns and fill with zeros
    missing = set(feature_names) - set(features_df.columns)
    if missing:
        for col in missing:
            features_df[col] = 0.0

    X = features_df[feature_names].values

    # LabelClassifier handles NaN and scaler internally via _prepare_features
    y_pred = classifier.predict(X)
    probabilities = classifier.predict_proba(X)
    confidence = np.max(probabilities, axis=1)

    # Build result DataFrame (same format as BatchClassifier.predict)
    result_df = pd.DataFrame()

    if "scene_id" in features_df.columns:
        result_df["scene_id"] = features_df["scene_id"].values
    elif "position" in features_df.columns:
        result_df["scene_id"] = features_df["position"].values

    if id_col in features_df.columns:
        result_df["object_id"] = features_df[id_col].values

    if "timepoint" in features_df.columns:
        result_df["timepoint"] = features_df["timepoint"].values

    # y_pred contains integer class indices (from LabelEncoder inverse_transform)
    result_df["predicted_class_id"] = y_pred
    result_df["predicted_class"] = [class_names[int(p)] if int(p) < len(class_names) else f"class_{p}" for p in y_pred]
    result_df["confidence"] = confidence

    for i, cls_name in enumerate(class_names):
        if i < probabilities.shape[1]:
            result_df[f"prob_{cls_name}"] = probabilities[:, i]

    if min_confidence > 0:
        low_conf = result_df["confidence"] < min_confidence
        result_df.loc[low_conf, "predicted_class"] = "uncertain"
        result_df.loc[low_conf, "predicted_class_id"] = -1

    return result_df


def _predict_with_label_classifier(classifier, loader, min_confidence, predictions_path):
    """Stream a LabelClassifier's predictions for ``loader``'s table into ``predictions_path``."""
    from bfs2.classification.batch_classifier import prediction_block_rows, reblocked, write_predictions_csv

    # Fall back to loader's feature columns for models saved before
    # the _feature_columns fix
    feature_names = classifier.feature_columns or loader.feature_columns
    id_col = loader.get_primary_id_column()
    if loader.table.num_rows == 0:
        # Before anything is written: an empty run would leave a 0-byte predictions.csv.
        raise ValueError(f"The features table {loader.table.path} has no rows; there is nothing to predict.")
    present = set(loader.table.columns)
    wanted = [c for c in dict.fromkeys([*feature_names, "scene_id", "position", id_col, "timepoint"]) if c in present]
    rows = prediction_block_rows(None, len(wanted))
    blocks = (
        _label_classifier_predictions(classifier, frame, feature_names, id_col, min_confidence)
        for frame in reblocked(loader.frames(wanted), rows)
    )
    return write_predictions_csv(blocks, predictions_path, loader.table.num_rows)


def run_prediction(params, project_root, model_path, min_confidence):
    """Execute batch prediction as a background job."""
    # Use the same feature file selected in the Training Data tab
    features_path_str = get_state("cls_features_path")
    if not features_path_str or not Path(features_path_str).exists():
        st.error("Please select a valid features file in the Training Data tab first.")
        return

    features_path = Path(features_path_str)
    project_root = Path(project_root)
    model_path = Path(model_path)

    def _prediction_worker(job: JobState) -> dict:
        return _predict_all_cells(
            job,
            features_path=features_path,
            project_root=project_root,
            model_path=model_path,
            min_confidence=min_confidence,
        )

    start_or_attach(
        "classifier_prediction",
        project_root,
        _prediction_worker,
        on_complete=_prediction_on_complete,
        render_summary=_render_prediction_summary,
        label="batch prediction",
    )


def _predict_all_cells(
    job: JobState, *, features_path: Path, project_root: Path, model_path: Path, min_confidence: float
) -> dict:
    """Load, predict, save. Runs on the job thread: no Streamlit calls in here."""
    from bfs2.classification import BatchClassifier, ClassifierTrainer
    from bfs2.classification.feature_loader import StreamingFeatureLoader

    notes: list[str] = [f"Using features file: {features_path.name}"]
    job.update(total=3, completed=0, current="Loading features...")

    # Streamed: features are read and predictions written one row block at a
    # time, so neither table is ever held whole.
    loader = StreamingFeatureLoader(features_path)
    columns = loader.table.columns

    if job.stop_requested:
        return _stopped_result(notes)
    job.update(completed=1, current="Generating predictions for all scenes...")
    predictions_dir = project_root / "classifier_predictions" / model_path.stem
    predictions_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = predictions_dir / "predictions.csv"
    # Load model - auto-detect format (ClassifierTrainer vs LabelClassifier).
    # Only the load is probed for the KeyError that marks the other format; a
    # KeyError raised by prediction itself must surface as the real error.
    trainer = None
    try:
        trainer = ClassifierTrainer.load(model_path)
    except KeyError:
        pass  # LabelClassifier pickle format (GPU/cuML models)
    if trainer is not None:
        batch = BatchClassifier(trainer)
        class_names = trainer.class_names if hasattr(trainer, "class_names") else []
        summary = batch.predict_to_csv(loader, predictions_path, min_confidence=min_confidence)
    else:
        from bfs2.classification.classifier import LabelClassifier

        classifier = LabelClassifier.load(model_path)
        class_names = classifier.class_names
        summary = _predict_with_label_classifier(classifier, loader, min_confidence, predictions_path)

    notes.append(f"Loaded {len(loader)} total cells")
    if "scene_id" in columns:
        notes.append(f"Scenes: {summary.n_scenes}")
    elif "position" in columns:
        notes.append(f"Positions: {summary.n_scenes}")
    if "timepoint" in columns:
        notes.append(f"Timepoints: {summary.n_timepoints}")
    job.update(completed=3, current=f"Generated {summary.n_predictions} predictions")
    return {
        "ok": True,
        "notes": notes,
        "summary": summary,
        "class_names": list(class_names),
        "predictions_path": str(predictions_path),
    }


def _prediction_on_complete(job: JobState) -> None:
    if job.status == "completed" and job.result.get("ok"):
        add_completed_stage("classification", save_to_csv=True)


def _render_prediction_summary(job: JobState) -> None:
    r = job.result
    for line in r.get("notes", []):
        st.info(line)
    if job.status != "completed" or not r.get("ok"):
        if job.status == "stopped":
            st.warning("Prediction stopped by request")
        return
    summary = r["summary"]
    class_names = r.get("class_names", [])
    st.success(f"Generated {summary.n_predictions} predictions across all scenes and timepoints")
    st.write(f"Mean confidence: {summary.mean_confidence:.1%}")

    # Show scene distribution WITH class counts
    if summary.scene_class_sizes is not None:
        subsection("Class Distribution by Scene")
        scene_class_counts = summary.scene_class_sizes.unstack(fill_value=0)
        # Ensure all classes are represented, in class_names order
        for cls in class_names:
            if cls not in scene_class_counts.columns:
                scene_class_counts[cls] = 0
        ordered_cols = [c for c in class_names if c in scene_class_counts.columns]
        other_cols = [c for c in scene_class_counts.columns if c not in ordered_cols]
        scene_class_counts = scene_class_counts[ordered_cols + other_cols]
        scene_class_counts["Total"] = scene_class_counts.sum(axis=1)
        st.dataframe(scene_class_counts, width="stretch")
        with st.expander("Class Distribution (Percentages)"):
            scene_class_pct = scene_class_counts.div(scene_class_counts["Total"], axis=0) * 100
            scene_class_pct = scene_class_pct.drop(columns=["Total"])
            st.dataframe(scene_class_pct.round(1).astype(str) + "%", width="stretch")

    # Show timepoint distribution if available
    if summary.timepoint_class_sizes is not None and summary.n_timepoints > 1:
        subsection("Class Distribution by Timepoint")
        tp_class_counts = summary.timepoint_class_sizes.unstack(fill_value=0)
        tp_class_counts["Total"] = tp_class_counts.sum(axis=1)
        st.dataframe(tp_class_counts, width="stretch")

    # Overall class distribution
    subsection("Overall Predicted Class Distribution")
    st.bar_chart(summary.class_counts)
    st.success(f"Predictions saved to: {r.get('predictions_path')}")
