"""
Classification Page for BFS2 Streamlit UI.

Handles cell annotation, model training, and classification with
support for multiple classifier types, GPU acceleration, and feature selection.

Ported from legacy classification_page.py with all features intact.
"""

from __future__ import annotations

import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

# ==================== AVAILABILITY CHECKS ====================
# ==================== ANALYTICS CATALOG HELPERS ====================
from .._analytics_pool import (
    load_pooled_features as _load_pooled_features,
)
from .._analytics_pool import (
    open_global_catalog as _open_global_catalog,
)
from .._analytics_pool import (
    safe_multiselect_default as _safe_multiselect_default,
)
from ..model_discovery import (
    build_classification_model_options,
    classification_model_error,
    list_classification_models,
)
from ..params import get_param, get_params, set_param
from ..state import add_completed_stage, get_state, is_stage_completed, restore_completed_stages_from_disk, set_state
from ..state_manager import sm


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
            if st.button("Disable catalog pool", key="cls_pool_disable_unavail"):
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
            do_pool = st.button("Build pooled training set", key="cls_pool_build")
        with col_b:
            save_tag = st.text_input("Save selection as tag", key="cls_pool_save_tag")
            apply_tag = st.button("Apply tag", key="cls_pool_apply_tag")
        with col_c:
            if st.button("Disable pool", key="cls_pool_disable") and get_state("cls_features_pool_active", False):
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


def check_cuml_available():
    """Check if cuML is available for GPU classification."""
    try:
        import cuml  # noqa: F401

        return True
    except ImportError:
        return False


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

    # Check for tracked masks in tracked/ folder
    tracked_root = project_root / "tracked"
    if tracked_root.exists():
        for subdir in tracked_root.iterdir():
            if subdir.is_dir() and subdir.name.endswith("_tracked"):
                available.append((f"Tracked - {subdir.name}", f"tracked/{subdir.name}"))

    # Check segmented directory for mask subdirs
    segmented = project_root / "segmented"
    if segmented.exists():
        for subdir in segmented.iterdir():
            if subdir.is_dir():
                if any(subdir.rglob("*_cp_masks*.tif")):
                    available.append((f"Segmentation - {subdir.name}", f"segmented/{subdir.name}"))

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
    del mtime_ns  # part of the cache key only
    if path_str.endswith(".parquet"):
        df = pd.read_parquet(path_str)
    else:
        df = pd.read_csv(path_str)
    return len(df), list(df.columns), df.head(3).copy()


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
    return [
        "interphase",
        "prophase",
        "prometaphase",
        "metaphase",
        "anaphase",
        "telophase",
        "cytokinesis",
        "apoptosis",
        "artifact",
    ]


# ==================== MAIN RENDER FUNCTION ====================


def render_classification_page():
    """Render the Classification page."""
    st.subheader("Classification")
    st.markdown("Train classifiers and predict cell phenotypes using extracted features.")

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

        if st.button("Scan Project for Existing Data", key="scan_project_cls"):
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
            st.info("GPU RandomForest unavailable (cuML - Linux)")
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
        ["Annotation Template", "Launch Annotator", "Training Data", "Train Model", "Predict", "Model Management"]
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

    # ==================== PREDICT ====================
    with tabs[4]:
        render_predict_tab(params, project_root)

    # ==================== MODEL MANAGEMENT ====================
    with tabs[5]:
        render_model_management_tab(params, project_root)


# ==================== TAB RENDERERS ====================


def render_annotation_template_tab(params: dict, project_root: Path):
    """Render annotation template selection tab."""
    st.markdown("### Annotation Template")
    st.caption("Select or customize the annotation classes for classification")

    # Check for existing annotation files
    annotations_dir = project_root / "annotations"
    existing_annotation_files = []
    if annotations_dir.exists():
        existing_annotation_files = list(annotations_dir.glob("*.json"))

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

        st.markdown("**Edit Classes:**")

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
            if st.button("Add", key="cls_add_class"):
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
    st.markdown("**Annotation Classes, Colors & Keyboard Shortcuts:**")

    default_colors = [
        "#FF0000",
        "#00FF00",
        "#0000FF",
        "#FFFF00",
        "#FF00FF",
        "#00FFFF",
        "#FFA500",
        "#800080",
        "#008000",
        "#FFC0CB",
    ]

    # Initialize class colors from session state or defaults
    class_colors = get_state("cls_class_colors", {})
    if not isinstance(class_colors, dict):
        class_colors = {}

    num_cols = min(3, len(class_names)) if class_names else 1
    cols = st.columns(num_cols)

    for i, cls_name in enumerate(class_names):
        col_idx = i % num_cols
        shortcut = shortcuts.get(cls_name, "")
        default_color = class_colors.get(cls_name, default_colors[i % len(default_colors)])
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

    st.caption(f"Total: {len(class_names)} classes. Press the shortcut key in Napari to quickly assign a class.")

    # Save to params
    set_param("cls_custom_classes", ",".join(class_names), save=True)


def render_launch_annotator_tab(params: dict, project_root: Path):  # pragma: no cover
    """Render Napari annotator launch tab."""
    st.markdown("### Launch Napari Annotator")
    st.caption("Launch Napari with the annotation widget to interactively label cells for training")

    class_names = get_state("cls_class_names", get_default_mitotic_classes())

    # Source Selection
    st.markdown("**Data Sources**")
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
    st.markdown("**Annotation Settings**")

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
    st.markdown("**View Predictions (Optional)**")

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

    if st.button("Launch Napari Annotator", key="launch_napari_annotator", type="primary"):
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
                    # Read voxel sizes from params; guard against None or blank string values
                    def _parse_voxel(value: object, default: float) -> float:
                        text = "" if value is None else str(value).strip()
                        return float(text) if text else default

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
                    # timestamped log file under performance_reports/
                    # napari_launch_log/, keeping these alongside other
                    # pipeline performance artifacts instead of cluttering
                    # the annotations JSON directory.
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    launch_log_dir = project_root / "performance_reports" / "napari_launch_log"
                    launch_log_dir.mkdir(parents=True, exist_ok=True)
                    log_file = launch_log_dir / f"napari_launch_{timestamp}.log"
                    log_fh = open(log_file, "w", encoding="utf-8")
                    try:
                        if platform.system() == "Windows":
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


def render_training_data_tab(params: dict, project_root: Path):
    """Render training data loading tab."""
    st.markdown("### Training Data")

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

        annotation_files = list(annotations_dir.glob("*.json")) + list(annotations_dir.glob("*.csv"))
        if annotation_files:
            annotation_file_options = [f.name for f in annotation_files]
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
        if st.button("Show / Hide Sample Data", key="cls_toggle_sample_data"):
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
    st.markdown("### Model Configuration")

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
    st.markdown("### Feature Selection")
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
        )

    # Class weight balancing
    sm.checkbox(
        "Use Balanced Class Weights",
        "cls_use_balanced_weights",
        default=False,
        help="Apply class_weight='balanced' to handle imbalanced classes. "
        "Recommended when some classes have far fewer samples than others.",
    )

    # Show feature selection curve if requested
    model_type = sm.get("cls_model_type")
    cv_folds = sm.get("cls_cv_folds")
    normalize_method = sm.get("cls_normalize")
    use_top_features = sm.get("cls_use_top_features")
    n_top_features = sm.get("cls_n_top_features")
    use_balanced_weights = sm.get("cls_use_balanced_weights")

    if compute_curve_button:
        compute_and_show_feature_curve(params, project_root, model_type, cv_folds, normalize_method)

    # Show model description
    st.divider()
    if model_type == "gpu_random_forest":
        st.caption("GPU Random Forest - Fast GPU-accelerated classifier using cuML")
    elif model_type in available_classifiers:
        st.caption(f"{available_classifiers[model_type]['description']}")

    st.divider()
    st.markdown("### Train Classifier")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        train_button = st.button("Train Classifier", type="primary", key="cls_train_button")

    with col2:
        evaluate_button = st.button(
            "Evaluate Model", key="cls_evaluate_button", help="Show ROC curves, confusion matrix, and detailed metrics"
        )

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

    if train_button:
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
        )

    if evaluate_button:
        show_evaluation_popup(project_root)


def show_evaluation_popup(project_root: Path):
    """Show evaluation metrics popup with ROC curves and confusion matrix, and save report."""
    # Check if we have a trained model in session state
    trainer = get_state("cls_trained_model")
    model_name = "classifier"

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
        st.markdown("### Performance Summary")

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
        col_cm, col_roc = st.columns(2)

        with col_cm:
            st.markdown("### Confusion Matrix")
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
                    st.pyplot(fig)
                    plt.close()
                except ImportError:
                    st.caption("Install matplotlib and seaborn for heatmap visualization")
            except Exception as e:
                st.error(f"Error displaying confusion matrix: {e}")

        with col_roc:
            st.markdown("### ROC Curves")
            roc_data = trainer.get_roc_curve_data()

            if roc_data:
                try:
                    import matplotlib.pyplot as plt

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
                    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.5)")
                    ax.set_xlim([0.0, 1.0])
                    ax.set_ylim([0.0, 1.05])
                    ax.set_xlabel("False Positive Rate")
                    ax.set_ylabel("True Positive Rate")
                    ax.set_title("ROC Curves (One-vs-Rest)")
                    ax.legend(loc="lower right", fontsize=8)
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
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
        st.markdown("### Per-Class Metrics")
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
        st.markdown("### Top Feature Importances")
        importance_df = trainer.get_feature_importance_df()
        if importance_df is not None:
            top_n = min(20, len(importance_df))
            top_features = importance_df.head(top_n)

            # Bar chart
            try:
                st.bar_chart(data=top_features.set_index("feature")["importance"], width="stretch")
            except Exception:
                pass

            # Also show as table
            st.dataframe(top_features, hide_index=True, width="stretch")
        else:
            st.info("Feature importances not available for this model type")


def render_predict_tab(params: dict, project_root: Path):
    """Render prediction tab."""
    st.markdown("### Apply Predictions")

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
        predict_button = st.button("Predict All Cells", key="cls_predict_button", type="primary")

    if predict_button:
        model_error = classification_model_error(model_path)
        if model_error:
            st.error(model_error)
        else:
            run_prediction(params, project_root, model_path, sm.get("cls_min_confidence"))


def render_model_management_tab(params: dict, project_root: Path):
    """Render model export/import tab."""
    st.markdown("### Model Management")
    st.caption("Export trained models for reuse or import models from other projects")

    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)

    col_save, col_load = st.columns(2)

    with col_save:
        st.markdown("**Export Model**")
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
        st.markdown("**Import Model**")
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
    if st.button("Save Classification Settings", key="cls_save_settings"):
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


# ==================== ACTION FUNCTIONS ====================


def compute_and_show_feature_curve(params, project_root, model_type, cv_folds, normalize_method):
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
                FeatureLoader,
            )

            # Load features
            if features_path.endswith(".parquet"):
                features_df = pd.read_parquet(features_path)
                import tempfile

                with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
                    features_df.to_csv(f.name, index=False)
                    loader = FeatureLoader.from_csv(f.name)
            else:
                loader = FeatureLoader.from_csv(features_path)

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
            trainer.fit(X, y, class_names=class_names_filtered, feature_names=loader.feature_columns, cv_folds=cv_folds)

            # Progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()

            def progress_callback(current, total, message):
                progress_bar.progress(current / total)
                status_text.text(message)

            curve_data = trainer.compute_feature_selection_curve(
                X, y, cv_folds=cv_folds, progress_callback=progress_callback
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

                fig, ax = plt.subplots(figsize=(10, 6))

                n_features = curve_data["n_features"]
                cv_mean = curve_data["cv_accuracy_mean"]
                cv_std = curve_data["cv_accuracy_std"]
                balanced_acc = curve_data["balanced_accuracy"]

                # Plot CV accuracy with error band
                ax.plot(n_features, cv_mean, "b-o", label="CV Accuracy", linewidth=2, markersize=6)
                ax.fill_between(
                    n_features,
                    [m - s for m, s in zip(cv_mean, cv_std, strict=False)],
                    [m + s for m, s in zip(cv_mean, cv_std, strict=False)],
                    alpha=0.2,
                    color="blue",
                )

                # Plot balanced accuracy
                ax.plot(n_features, balanced_acc, "g--s", label="Balanced Accuracy", linewidth=2, markersize=5)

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
):
    """Execute model training with optional feature selection."""
    features_path = get_state("cls_features_path")
    annotations_path = get_state("cls_annotations_path")

    if features_path is None or not Path(features_path).exists():
        st.error("Please select a valid features file")
        return

    if annotations_path is None or not Path(annotations_path).exists():
        st.error("Please select or create annotations first. Use Napari to annotate cells.")
        return

    with st.spinner("Training classifier..."):
        try:
            # Import classification modules
            from bfs2.classification import (
                CellAnnotationManager,
                ClassifierTrainer,
                FeatureLoader,
                LabelClassifier,
                ReportGenerator,
            )

            # Load features
            if features_path.endswith(".parquet"):
                # FeatureLoader doesn't have from_parquet, load manually
                features_df = pd.read_parquet(features_path)
                # Create a temporary CSV for FeatureLoader
                import tempfile

                with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
                    features_df.to_csv(f.name, index=False)
                    loader = FeatureLoader.from_csv(f.name)
            else:
                loader = FeatureLoader.from_csv(features_path)
            st.write(f"Loaded {len(loader)} samples with {len(loader.feature_columns)} features")

            # Apply normalization
            if normalize_method != "none":
                loader.normalize(method=normalize_method)

            # Load annotations
            if str(annotations_path).endswith(".csv"):
                ann_manager = CellAnnotationManager.load_csv(annotations_path)
            else:
                ann_manager = CellAnnotationManager.load(annotations_path)

            st.write(f"Loaded {len(ann_manager)} annotations")
            st.write(f"Class distribution: {ann_manager.get_class_counts()}")

            # Get training data
            X, y, sample_ids = loader.get_training_data(ann_manager)

            if len(X) == 0:
                st.error("No matching samples found between features and annotations")
                return

            class_names_filtered = loader.get_training_class_names()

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

                st.success("GPU Training complete!")

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Accuracy", f"{accuracy:.1%}")
                with col2:
                    st.metric("Balanced Accuracy", f"{balanced_acc:.1%}")

                st.markdown("#### Per-Class Metrics")
                metrics_df = pd.DataFrame(
                    {
                        "Class": actual_class_names,
                        "Precision": precision,
                        "Recall": recall,
                        "F1 Score": f1,
                    }
                )
                st.dataframe(metrics_df, hide_index=True)

                # Save scaler and feature columns so prediction works correctly
                gpu_classifier.scaler = loader.scaler
                gpu_classifier.normalize_method = normalize_method
                gpu_classifier._feature_columns = loader.feature_columns

                # Save model
                models_dir = project_root / "models"
                models_dir.mkdir(exist_ok=True)
                if add_timestamp_model:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    model_path = models_dir / f"{model_type}_classifier_{timestamp}.pkl"
                else:
                    model_path = models_dir / f"{model_type}_classifier.pkl"
                gpu_classifier.save(model_path)
                st.success(f"Model saved to: {model_path}")

            else:
                # Use sklearn ClassifierTrainer
                import numpy as np

                # Build model_params with optional balanced class weights
                model_params = None
                if use_balanced_weights:
                    from bfs2.classification.classifier_trainer import (
                        inject_balanced_class_weight,
                    )

                    model_params, balanced_info = inject_balanced_class_weight(model_type, None)
                    if balanced_info:
                        st.info(balanced_info)
                    else:
                        st.info("Using balanced class weights to handle class imbalance")

                feature_names_to_use = loader.feature_columns
                X_train = X

                # Feature Selection: Train initial model to get importances, then retrain with top features
                if use_top_features and n_top_features < len(loader.feature_columns):
                    st.info(f"Feature selection: Training initial model to determine top {n_top_features} features...")

                    # Train preliminary model to get feature importances
                    preliminary_trainer = ClassifierTrainer(model_type=model_type, model_params=model_params)
                    preliminary_trainer.fit(
                        X,
                        y,
                        class_names=class_names_filtered,
                        feature_names=loader.feature_columns,
                        cv_folds=cv_folds,
                    )

                    # Get top features
                    top_features = preliminary_trainer.get_top_features(n_top_features)
                    st.success(f"Selected top {len(top_features)} features by importance")

                    # Show top features preview
                    with st.expander("Top Features Selected"):
                        importance_df = preliminary_trainer.get_feature_importance_df()
                        if importance_df is not None:
                            st.dataframe(importance_df.head(n_top_features), hide_index=True)

                    # Filter X to only use top features
                    feature_indices = [
                        loader.feature_columns.index(f) for f in top_features if f in loader.feature_columns
                    ]
                    X_train = X[:, feature_indices]
                    feature_names_to_use = top_features
                    st.info(f"Retraining with {len(feature_names_to_use)} selected features...")

                # Train final model
                trainer = ClassifierTrainer(model_type=model_type, model_params=model_params)
                result = trainer.fit(
                    X_train,
                    y,
                    class_names=class_names_filtered,
                    feature_names=feature_names_to_use,
                    cv_folds=cv_folds,
                )
                result.annotations_file = str(annotations_path)
                result.features_file = str(features_path)

                # Save scaler so prediction applies the same normalization.
                # When using top features, subset the scaler to match the
                # reduced feature set (the full scaler was fit on all features).
                if use_top_features and loader.scaler is not None and feature_names_to_use != loader.feature_columns:
                    from sklearn.base import clone

                    feature_indices = [
                        loader.feature_columns.index(f) for f in feature_names_to_use if f in loader.feature_columns
                    ]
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

                # Store trainer in session state for evaluate button
                set_state("cls_trained_model", trainer)

                st.success("Training complete!")
                st.caption(
                    "Note: Metrics computed using cross-validated (out-of-fold) predictions for realistic estimates"
                )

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

                # Per-class metrics
                st.markdown("#### Per-Class Metrics")
                n_classes = min(
                    len(result.class_names) if result.class_names else 0,
                    len(result.precision) if result.precision is not None else 0,
                    len(result.recall) if result.recall is not None else 0,
                    len(result.f1) if result.f1 is not None else 0,
                )
                if n_classes > 0:
                    metrics_data = {
                        "Class": result.class_names[:n_classes],
                        "Precision": [f"{p:.3f}" for p in result.precision[:n_classes]],
                        "Recall": [f"{r:.3f}" for r in result.recall[:n_classes]],
                        "F1 Score": [f"{f:.3f}" for f in result.f1[:n_classes]],
                    }
                    # Add AUC per class if available
                    if result.roc_auc:
                        auc_values = []
                        for cls_name in result.class_names[:n_classes]:
                            auc_val = result.roc_auc.get(cls_name)
                            auc_values.append(f"{auc_val:.3f}" if auc_val else "N/A")
                        metrics_data["AUC"] = auc_values

                    metrics_df = pd.DataFrame(metrics_data)
                    st.dataframe(metrics_df, hide_index=True)

                # Save model
                models_dir = project_root / "models"
                models_dir.mkdir(exist_ok=True)
                if add_timestamp_model:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    model_path = models_dir / f"{model_type}_classifier_{timestamp}.pkl"
                else:
                    model_path = models_dir / f"{model_type}_classifier.pkl"
                trainer.save(model_path)
                st.success(f"Model saved to: {model_path}")

                # Generate report
                if generate_report:
                    st.markdown("#### Generating Diagnostic Report...")
                    model_name = model_path.stem
                    reports_dir = project_root / "reports" / model_name
                    reports_dir.mkdir(parents=True, exist_ok=True)

                    try:
                        generator = ReportGenerator()
                        report = generator.generate(result)
                        saved_files = report.save(reports_dir, prefix="report")
                        st.success(f"Report saved to: {reports_dir}")
                        for f in saved_files:
                            st.write(f"  - {f.name}")
                    except Exception as e:
                        st.warning(f"Report generation failed: {e}")

            add_completed_stage("classification", save_to_csv=True)

        except ImportError as e:
            st.error(f"Missing classification module: {e}")
            st.info("Install required packages: pip install scikit-learn")
        except Exception as e:
            st.error(f"Training failed: {e}")
            import traceback

            st.code(traceback.format_exc())


def _predict_with_label_classifier(classifier, loader, min_confidence):
    """Build predictions DataFrame from a LabelClassifier (GPU/cuML model).

    Produces the same DataFrame format as BatchClassifier.predict() so the
    display/save logic in run_prediction() works unchanged.
    """
    import numpy as np

    features_df = loader.data
    class_names = classifier.class_names
    feature_names = classifier.feature_columns

    # Fall back to loader's feature columns for models saved before
    # the _feature_columns fix
    if not feature_names:
        feature_names = loader.feature_columns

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

    id_col = loader.get_primary_id_column()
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


def run_prediction(params, project_root, model_path, min_confidence):
    """Execute batch prediction."""
    # Use the same feature file selected in the Training Data tab
    features_path_str = get_state("cls_features_path")
    if not features_path_str or not Path(features_path_str).exists():
        st.error("Please select a valid features file in the Training Data tab first.")
        return

    features_path = Path(features_path_str)

    with st.spinner("Generating predictions for all scenes..."):
        try:
            from bfs2.classification import BatchClassifier, ClassifierTrainer, FeatureLoader

            st.info(f"Using features file: {features_path.name}")

            # Load the selected feature file
            if features_path.suffix == ".parquet":
                features_df = pd.read_parquet(features_path)
                import tempfile

                with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp:
                    features_df.to_csv(tmp.name, index=False)
                    loader = FeatureLoader.from_csv(tmp.name)
            else:
                loader = FeatureLoader.from_csv(features_path)

            st.info(f"Loaded {len(loader.data)} total cells")

            # Check for scene_id column and show details
            if "scene_id" in loader.data.columns:
                unique_scenes = loader.data["scene_id"].nunique()
                st.info(f"Scenes: {unique_scenes}")
            elif "position" in loader.data.columns:
                unique_scenes = loader.data["position"].nunique()
                st.info(f"Positions: {unique_scenes}")

            # Check for timepoint column
            if "timepoint" in loader.data.columns:
                unique_timepoints = loader.data["timepoint"].nunique()
                st.info(f"Timepoints: {unique_timepoints}")

            # Load model - auto-detect format (ClassifierTrainer vs LabelClassifier)
            try:
                trainer = ClassifierTrainer.load(model_path)
                batch = BatchClassifier(trainer)
                class_names = trainer.class_names if hasattr(trainer, "class_names") else []
                predictions = batch.predict(loader, min_confidence=min_confidence)
            except KeyError:
                # LabelClassifier pickle format (GPU/cuML models)
                from bfs2.classification.classifier import LabelClassifier

                classifier = LabelClassifier.load(model_path)
                class_names = classifier.class_names
                predictions = _predict_with_label_classifier(classifier, loader, min_confidence)

            # Display summary
            st.success(f"Generated {len(predictions)} predictions across all scenes and timepoints")
            st.write(f"Mean confidence: {predictions['confidence'].mean():.1%}")

            # Show scene distribution WITH class counts
            if "scene_id" in predictions.columns:
                st.markdown("#### Class Distribution by Scene")

                # Create pivot table: scene_id vs predicted_class counts
                scene_class_counts = predictions.groupby(["scene_id", "predicted_class"]).size().unstack(fill_value=0)

                # Ensure all classes are represented
                for cls in class_names:
                    if cls not in scene_class_counts.columns:
                        scene_class_counts[cls] = 0

                # Reorder columns to match class_names order
                ordered_cols = [c for c in class_names if c in scene_class_counts.columns]
                other_cols = [c for c in scene_class_counts.columns if c not in ordered_cols]
                scene_class_counts = scene_class_counts[ordered_cols + other_cols]

                # Add total column
                scene_class_counts["Total"] = scene_class_counts.sum(axis=1)

                st.dataframe(scene_class_counts, width="stretch")

                # Show as percentage too
                with st.expander("Class Distribution (Percentages)"):
                    scene_class_pct = scene_class_counts.div(scene_class_counts["Total"], axis=0) * 100
                    scene_class_pct = scene_class_pct.drop(columns=["Total"])
                    st.dataframe(scene_class_pct.round(1).astype(str) + "%", width="stretch")

            # Show timepoint distribution if available
            if "timepoint" in predictions.columns and predictions["timepoint"].nunique() > 1:
                st.markdown("#### Class Distribution by Timepoint")
                tp_class_counts = predictions.groupby(["timepoint", "predicted_class"]).size().unstack(fill_value=0)
                tp_class_counts["Total"] = tp_class_counts.sum(axis=1)
                st.dataframe(tp_class_counts, width="stretch")

            # Overall class distribution
            st.markdown("#### Overall Predicted Class Distribution")
            class_counts = predictions["predicted_class"].value_counts()
            st.bar_chart(class_counts)

            # Save predictions
            model_name = model_path.stem
            predictions_dir = project_root / "classifier_predictions" / model_name
            predictions_dir.mkdir(parents=True, exist_ok=True)
            predictions_path = predictions_dir / "predictions.csv"
            predictions.to_csv(predictions_path, index=False)
            st.success(f"Predictions saved to: {predictions_path}")

            add_completed_stage("classification", save_to_csv=True)

        except ImportError as e:
            st.error(f"Missing classification module: {e}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            import traceback

            st.code(traceback.format_exc())
