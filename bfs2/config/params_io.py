"""Streamlit-free CSV parameter I/O for BFS2.

The Streamlit UI, the CLI, and the ``bfs2.api`` shims all read and migrate
``processing_parameters.csv`` files. The original implementation lived in
``bfs2.ui.streamlit_app.params`` which created import cycles between
``bfs2.api`` / ``bfs2.cli`` (which call into it) and ``bfs2.ui`` (which
in turn calls back into ``bfs2.api``). Pulling the pure-data helpers down
into ``bfs2.config`` — a leaf package — breaks the cycle.

The Streamlit module re-exports these symbols for back-compat so existing
UI code continues to work unchanged.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils.path_utils import atomic_replace, win_safe_path
from ._default_params import DEFAULT_PARAMS, PARAMS_COLUMNS

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_PARAMS",
    "PARAMS_COLUMNS",
    "deserialize_mask_sets",
    "ensure_default_params",
    "get_param",
    "get_scale_factor",
    "load_params_csv",
    "migrate_params_csv",
    "parse_z_range",
    "save_params_csv",
    "serialize_mask_sets",
    "update_params_in_csv",
]


def serialize_mask_sets(mask_sets: list[tuple[str, str, str]]) -> str:
    """Serialize mask sets to the ``feat_mask_sets`` JSON blob.

    Each tuple is ``(dir, pattern, label)``. Returns a JSON array of
    ``{"dir": ..., "pattern": ..., "label": ...}`` objects (empty string for
    an empty selection so the CSV stays empty-safe).
    """
    if not mask_sets:
        return ""
    return json.dumps([{"dir": d, "pattern": p, "label": label} for d, p, label in mask_sets])


def deserialize_mask_sets(blob: str) -> list[tuple[str, str, str]]:
    """Parse the ``feat_mask_sets`` JSON blob back into ``(dir, pattern, label)`` tuples.

    Returns an empty list for an empty/blank/malformed blob so the indexed
    fallback path can take over.
    """
    if not blob or not str(blob).strip():
        return []
    try:
        data = json.loads(blob)
    except (ValueError, TypeError):
        return []
    out: list[tuple[str, str, str]] = []
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict):
                d = str(entry.get("dir", ""))
                if not d:
                    continue
                raw_pattern = entry.get("pattern")
                pattern = str(raw_pattern).strip() if raw_pattern not in (None, "") else "*.tif"
                raw_label = entry.get("label")
                label = str(raw_label).strip() if raw_label not in (None, "") else "nuclei"
                out.append((d, pattern, label))
    return out


def _validate_params_columns(df: pd.DataFrame, csv_path: Path) -> None:
    """Raise a helpful ValueError if the CSV is missing required columns."""
    missing = [col for col in PARAMS_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Invalid parameters CSV at {csv_path}: missing columns {missing}. "
            f"Expected header: {PARAMS_COLUMNS}. Restore the header row "
            f"(comma-separated, no surrounding whitespace) and re-run."
        )


#: Rows whose registered default changed. A project CSV written before the change has no such row and silently picks
#: up the new default, so loading one names the change (once per file and process) with how to keep the old result.
CHANGED_DEFAULTS = {
    "seg_tile_grid": (
        "segmentation now uses the anchored tile grid (seg_tile_grid=anchored, the new default), which changes the "
        "masks; set seg_tile_grid=cellpose in this CSV to reproduce masks segmented by earlier BFS versions"
    ),
    "label_free_backend": (
        "label-free prediction now defaults to TensorRT (label_free_backend=tensorrt, fp16 engines verified "
        "against PyTorch); set label_free_backend=pytorch in this CSV to keep the earlier PyTorch predictions"
    ),
}
_warned_changed_defaults: set[tuple[str, str]] = set()


def _warn_changed_defaults(csv_path: Path, params: dict[str, str]) -> None:
    """Warn once per file and parameter when a project CSV (one with segmentation rows) lacks a CHANGED_DEFAULTS row."""
    if not any(name.startswith("seg_") for name in params):
        return
    for name, change in CHANGED_DEFAULTS.items():
        key = (str(csv_path), name)
        if name not in params and key not in _warned_changed_defaults:
            _warned_changed_defaults.add(key)
            logger.warning("%s has no %s row: %s", csv_path, name, change)


def load_params_csv(csv_path: Path, *, attempts: int = 20, delay: float = 0.02) -> dict[str, str]:
    """Load parameters from CSV file.

    A transient OS error is retried before giving up. This is the read-side twin
    of :func:`save_params_csv`'s atomic swap: on Windows, opening a file while
    another process renames over it can fail with a sharing violation, and this
    function's fallback is an empty dict -- which every caller then reads as "no
    parameters set" and silently replaces with defaults. Windows CI caught
    exactly that, a reader observing 0 of 400 rows mid-write.

    A file that is genuinely missing, malformed, or unreadable still degrades to
    ``{}`` with a warning, as before; only the transient case is retried.
    """
    params: dict[str, str] = {}
    # No exists() pre-check: Windows reports a file that is being replaced (delete pending) as
    # missing, which returned {} mid-write. A genuinely missing file raises FileNotFoundError below.
    last_os_error: OSError | None = None
    for attempt in range(max(1, attempts)):
        try:
            # dtype=str: a file whose values are all numeric would otherwise read "1" back as "1.0".
            df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, na_values=[""])
            _validate_params_columns(df, csv_path)
            for _, row in df.iterrows():
                value = row.get("Value", "")
                if pd.isna(value):
                    value = ""
                else:
                    value = str(value).strip()
                param_name = str(row.get("Parameter", "")).strip()
                if param_name:
                    params[param_name] = value
            _warn_changed_defaults(csv_path, params)
            return params
        except FileNotFoundError:
            return {}
        except OSError as e:
            # Transient: the file is being replaced right now. Retry.
            last_os_error = e
            params = {}
            if attempt == max(1, attempts) - 1:
                break
            time.sleep(delay)
        except Exception as e:  # noqa: BLE001 — malformed CSV: report and degrade
            logger.warning("Failed to load parameters from %s: %s", csv_path, e)
            return {}
    logger.warning("Failed to load parameters from %s: %s", csv_path, last_os_error)
    return params


def save_params_csv(csv_path: Path, params_rows: list[dict[str, str]], backup: bool = True) -> None:
    """Save parameters to CSV with optional timestamped backup.

    The write is atomic: the rows go to a temporary file in the same directory
    and are then moved into place with :func:`os.replace`. A plain
    ``df.to_csv(path)`` truncates the file and refills it, so any concurrent
    reader can observe a partial file — every parameter that had not been
    written yet is simply absent, and each caller then silently falls back to
    that parameter's default.

    That is not hypothetical. ``bfs batch`` migrates this file at startup, so
    launching it as N shards against one project had shards read the config
    mid-rewrite: two of four came up with ``crop_enabled``, ``denoise`` and
    ``black_reference`` all False and wrote 110 GB of uncropped output before
    anyone noticed. A reader now sees either the whole old file or the whole
    new one.

    The swap goes through :func:`atomic_replace` rather than ``os.replace``
    directly: on Windows the rename fails with ``PermissionError`` while any
    other handle has the destination open, so the very concurrency this exists
    to support would break it (Windows CI caught exactly that).
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(params_rows)
    # Ensure columns are in correct order
    for col in PARAMS_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[PARAMS_COLUMNS]

    # Every path here goes through win_safe_path: configs/ can sit past
    # MAX_PATH, and mkstemp/os.replace hit the same 260-char wall as open().
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{csv_path.stem}.", suffix=".tmp", dir=win_safe_path(csv_path.parent))
    os.close(tmp_fd)
    safe_tmp = win_safe_path(tmp_name)
    try:
        df.to_csv(safe_tmp, index=False)
        # atomic_replace, not os.replace: on Windows the swap fails with
        # PermissionError while a reader holds the destination open, which is
        # exactly the concurrent case this write exists for.
        atomic_replace(safe_tmp, csv_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(safe_tmp)
        raise

    # Create timestamped backup only on explicit user actions
    if backup:
        try:
            ts_name = f"{csv_path.stem}_{datetime.now():%Y%m%d_%H%M%S}{csv_path.suffix}"
            ts_path = csv_path.parent / ts_name
            df.to_csv(win_safe_path(ts_path), index=False)
        except Exception as e:
            logger.warning(f"Failed to create timestamped backup: {e}")


def ensure_default_params(csv_path: Path) -> dict[str, str]:
    """Ensure parameter CSV exists with defaults, return params dict."""
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        # No timestamped copy: a dated file full of defaults beside the real one is easy to
        # mistake for a project's saved settings.
        save_params_csv(csv_path, DEFAULT_PARAMS, backup=False)
    return load_params_csv(csv_path)


def _infer_stage_from_name(param_name: str) -> str:
    """Infer stage from parameter name prefix."""
    prefixes = {
        "seg_": "segment",
        "track_": "track",
        "feat_": "features",
        "cp_": "features",
        "zatt_": "preprocessing",
        "blackref_": "preprocessing",
        "denoise_": "denoise",
        "const_": "denoise",
        "cp3_": "denoise",
        "crop_": "load_data",
        "cls_": "classification",
        "classify_": "classification",
        "pipeline_": "pipeline",
        "ch": "io",  # ch0_name, ch1_name, etc.
        "voxel_": "metadata",
        "raw_": "preprocessing",
        "post_": "postprocess",
        "pp_": "postprocess",
        # Visualization prefixes
        "viz_": "visualization",
        "preview_": "visualization",
        "export_": "visualization",
        "fig_": "visualization",
        "figure_": "visualization",
        "proj_": "visualization",
        "zstack_": "visualization",
        "heatmap_": "visualization",
        "montage_": "visualization",
        "series_": "visualization",
        "count_": "visualization",
        "dist_": "visualization",
        "class_plot_": "visualization",
        "spatial_": "visualization",
    }
    for prefix, stage in prefixes.items():
        if param_name.startswith(prefix):
            return stage
    return "custom"


def canonical_denoise_method(value: object) -> str:
    """The denoise_method key (selfcal, constant, dynamic) for a key or a display label.

    Older projects and the batch-norm tools store labels such as "Dynamic Rescaling" and
    "Constant Rescaling". The runners match either, but the Preprocess page's radio only knows
    the keys and fell back to its default, which then got saved over the project's method.
    An empty or unrecognised value is returned unchanged.
    """
    text = "" if value is None else str(value).strip()
    low = text.lower()
    if "self" in low or "per-position" in low or "per position" in low:
        return "selfcal"
    if "constant" in low:
        return "constant"
    if "dynamic" in low:
        return "dynamic"
    return text


def _row_key(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row[c] for c in PARAMS_COLUMNS)


def migrate_params_csv(csv_path: Path) -> tuple[int, int, int]:
    """Migrate existing CSV: update stages from defaults, remove duplicates.

    Returns: (stages_updated, duplicates_removed, params_added)
    """
    if not csv_path.exists():
        return (0, 0, 0)

    # Build lookup from DEFAULT_PARAMS
    default_lookup = {p["Parameter"]: p for p in DEFAULT_PARAMS}

    # Known duplicates to remove (legacy names that have proper replacements)
    duplicates_to_remove = {
        "seg_nuclei_channel_index",  # Use nuclei_channel_index
        "seg_cyto_channel_index",  # Use cyto_channel_index
        "voxel_size_xy_um",  # Use voxel_xy_um
        "voxel_size_z_um",  # Use voxel_z_um
        "seg_flow_threshold",  # Use seg_nuclei_flow_threshold
        "seg_cellprob_threshold",  # Use seg_nuclei_cellprob_threshold
        "seg_min_size",  # Use seg_nuclei_min_size
        "seg_method",  # Use seg_nuclei_method / seg_cell_method
        "classify_type",  # Use cls_model_type (M-CLS2)
    }

    # Deregistered widget/collector keys with no live consumer. save_params_csv_simple
    # drops unregistered rows on the next GUI save, but headless projects never
    # re-save, so migration must remove the stale rows too.
    obsolete_to_remove = {
        "track_max_tracking_distance",
        "track_max_gap_dist",
        "track_max_gap_dist_um",
        "track_save_visualization",
        "track_save_data",
        "track_save_csv",
        "track_verbose_logging",
        "track_debug_mode",
        "feat_gpu_metrics",
        "feat_workers",
        "classify_n_estimators",
        "cls_template_type",
        "seg_nuclei_2d_stretch_method",
        "seg_nuclei_2d_enable_percentile_stretch",
        "seg_nuclei_2d_percentile_low",
        "seg_nuclei_2d_percentile_high",
        "seg_nuclei_2d_norm3d",
        "seg_nuclei_2d_invert",
        "seg_nuclei_3d_stretch_method",
        "seg_nuclei_3d_enable_percentile_stretch",
        "seg_nuclei_3d_percentile_low",
        "seg_nuclei_3d_percentile_high",
        "seg_nuclei_3d_norm3d",
        "seg_nuclei_3d_invert",
        "seg_cell_2d_stretch_method",
        "seg_cell_2d_enable_percentile_stretch",
        "seg_cell_2d_percentile_low",
        "seg_cell_2d_percentile_high",
        "seg_cell_2d_norm3d",
        "seg_cell_2d_invert",
        "seg_cell_3d_stretch_method",
        "seg_cell_3d_enable_percentile_stretch",
        "seg_cell_3d_percentile_low",
        "seg_cell_3d_percentile_high",
        "seg_cell_3d_norm3d",
        "seg_cell_3d_invert",
        "seg_stitch_noise_floor_value",
        "seg_flow_noise_floor_value",
        "seg_cell_stitch_noise_floor_value",
        "seg_cell_flow_noise_floor_value",
        "crop_mode",
        "pipeline_run_visualize",
        "pipeline_scenes",
        "seg_lf_nuclei",
        "seg_lf_cell",
        "seg_multi_roi_min_gap_vox",
        "seg_save_individual_slices",
        "seg_save_3d_masks",
        "pipeline_checkpoints",
        "feat_mask_type",
        "seg_custom_input_path",
    }

    # Parameters that should default to True (skip_if_exists should be True by default)
    params_default_true = {
        "raw_skip_if_exists",
        "blackref_skip_if_exists",
        "zatt_skip_if_exists",
        "denoise_skip_if_exists",
    }

    df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
    _validate_params_columns(df, csv_path)

    # Snapshot of what is on disk, so a migration that changes nothing can skip
    # the write entirely (see the no-op guard before save_params_csv below).
    _before = df.reindex(columns=PARAMS_COLUMNS).astype(str).to_dict(orient="records")

    # Force the Value column to object/string dtype. pandas (>=3) infers a
    # numeric/bool dtype when every row in a (small) CSV is numeric-looking,
    # and then ``df.at[idx, "Value"] = "<string>"`` raises TypeError. Params
    # are always stored as strings, so cast up front before the heal loops.
    df["Value"] = df["Value"].astype(object)

    stages_updated = 0
    duplicates_removed = 0
    params_added = 0

    # M-CLS2: collapse legacy classify_type into the canonical cls_model_type.
    # Mirror the post_zarr_pyramid rename-heal precedent: copy the legacy value
    # over BEFORE duplicate-removal drops classify_type, but only when
    # cls_model_type is absent/empty/default so a deliberate user choice (e.g.
    # "xgboost") survives the rename rather than resetting to "random_forest".
    if "classify_type" in set(df["Parameter"]):
        # Use the LAST occurrence to match the CSV loader, which resolves
        # duplicate parameter rows by last-wins (a stale earlier value must
        # not migrate over the canonical one).
        legacy_cls_val = str(df.loc[df["Parameter"] == "classify_type", "Value"].iloc[-1]).strip()
        cls_model_mask = df["Parameter"] == "cls_model_type"
        if legacy_cls_val:
            if cls_model_mask.any():
                existing_raw = df.loc[cls_model_mask, "Value"].iloc[-1]
                existing_val = "" if pd.isna(existing_raw) else str(existing_raw).strip()
                if existing_val in ("", "random_forest"):
                    df.loc[cls_model_mask, "Value"] = legacy_cls_val
            else:
                df = pd.concat(
                    [
                        df,
                        pd.DataFrame(
                            [
                                {
                                    "Parameter": "cls_model_type",
                                    "Value": legacy_cls_val,
                                    "Stage": "classification",
                                    "Description": "Classifier model type",
                                }
                            ]
                        ),
                    ],
                    ignore_index=True,
                )

    # Remove duplicates
    original_len = len(df)
    df = df[~df["Parameter"].isin(duplicates_to_remove | obsolete_to_remove)]
    duplicates_removed = original_len - len(df)

    # Update skip_if_exists params to True if they were False (old default)
    for idx, row in df.iterrows():
        param_name = row["Parameter"]
        if param_name in params_default_true:
            raw_value = row.get("Value", "")
            current_val = "" if pd.isna(raw_value) else str(raw_value).strip().lower()
            if current_val in ("false", "0", "no", ""):
                df.at[idx, "Value"] = "True"

    # Heal widget<->param sync keys: coerce legacy/empty/label values to the
    # canonical token + dtype the runners expect. These keys were historically
    # missing from DEFAULT_PARAMS or stored a human-readable display label, so
    # old CSVs may carry empty/invalid/label values that the headless runners
    # parse raw. Coerce them here so reload yields the canonical value.
    for idx, row in df.iterrows():
        param_name = row["Parameter"]
        raw_value = row.get("Value", "")
        current_val = "" if pd.isna(raw_value) else str(raw_value).strip()

        if param_name == "denoise_compression":
            if current_val.lower() not in ("zstd", "zlib", "none"):
                df.at[idx, "Value"] = "zstd"
            else:
                df.at[idx, "Value"] = current_val.lower()
        elif param_name in ("denoise_cudnn_benchmark", "denoise_force_device_sharding"):
            # Default-on flags: empty or unrecognized -> "true"; otherwise
            # normalize to the canonical "true"/"false" tokens.
            low = current_val.lower()
            if low in ("true", "1", "yes"):
                df.at[idx, "Value"] = "true"
            elif low in ("false", "0", "no"):
                df.at[idx, "Value"] = "false"
            else:
                df.at[idx, "Value"] = "true"
        elif param_name == "post_zarr_format":
            # Display label -> canonical token ("v2 (napari compatible)" -> "2").
            if current_val not in ("2", "3", "auto"):
                low = current_val.lower()
                df.at[idx, "Value"] = "auto" if "auto" in low else ("3" if "v3" in low else "2")
        elif param_name == "denoise_method":
            # Display labels ("Dynamic Rescaling", "Constant Rescaling" from batch-norm) -> keys.
            df.at[idx, "Value"] = canonical_denoise_method(current_val)
        elif param_name == "post_compression_backend":
            # Display label -> canonical backend token.
            if current_val not in ("blosc", "nvcomp"):
                df.at[idx, "Value"] = "nvcomp" if "nvcomp" in current_val.lower() else "blosc"
        elif param_name == "crop_threshold_mode":
            # Align legacy capitalized/display vocabulary to canonical lowercase
            # tokens: percentile, otsu, manual, auto.
            low = current_val.lower()
            if "percentile" in low:
                df.at[idx, "Value"] = "percentile"
            elif "otsu" in low:
                df.at[idx, "Value"] = "otsu"
            elif "manual" in low:
                df.at[idx, "Value"] = "manual"
            elif "auto" in low or "robust" in low:
                df.at[idx, "Value"] = "auto"
            elif low == "":
                df.at[idx, "Value"] = "percentile"
        elif param_name == "track_search_radius":
            # M-TRK2: canonical sentinel is the lowercase string "auto"; any
            # numeric value passes through unchanged. Normalize case/blank of
            # the sentinel so the CSV carries a consistent representation that
            # the CLI/adapter consumers ("auto" -> auto, else float) can match.
            low = current_val.lower()
            if low in ("auto", ""):
                df.at[idx, "Value"] = "auto"
            else:
                df.at[idx, "Value"] = current_val

    # Update stages from defaults
    for idx, row in df.iterrows():
        param_name = row["Parameter"]
        if param_name in default_lookup:
            correct_stage = default_lookup[param_name]["Stage"]
            if row.get("Stage") != correct_stage:
                df.at[idx, "Stage"] = correct_stage
                stages_updated += 1
        elif row.get("Stage") == "custom":
            # Infer stage from parameter prefix
            stage = _infer_stage_from_name(param_name)
            if stage != "custom":
                df.at[idx, "Stage"] = stage
                stages_updated += 1

    # Migrate legacy post_zarr_pyramid -> post_pyramid_enabled / post_pyramid_levels
    # before adding defaults so existing projects keep their pyramid behaviour on upgrade.
    existing_params_set = set(df["Parameter"])
    if "post_zarr_pyramid" in existing_params_set:
        legacy_row = df[df["Parameter"] == "post_zarr_pyramid"].iloc[0]
        legacy_val = str(legacy_row.get("Value", "0")).strip()
        try:
            legacy_levels = int(legacy_val)
        except (ValueError, TypeError):
            legacy_levels = 0
        if legacy_levels > 0:
            # Migrate each new key independently so a partially-migrated CSV
            # (e.g. has post_pyramid_enabled but missing post_pyramid_levels)
            # still inherits the legacy levels value rather than the default.
            rows_to_add: list[dict[str, str]] = []
            if "post_pyramid_enabled" not in existing_params_set:
                rows_to_add.append(
                    {
                        "Parameter": "post_pyramid_enabled",
                        "Value": "True",
                        "Stage": "postprocess",
                        "Description": "Generate multi-resolution pyramid levels",
                    }
                )
            if "post_pyramid_levels" not in existing_params_set:
                rows_to_add.append(
                    {
                        "Parameter": "post_pyramid_levels",
                        "Value": str(legacy_levels),
                        "Stage": "postprocess",
                        "Description": "Number of pyramid levels (0 = auto)",
                    }
                )
            if rows_to_add:
                df = pd.concat([df, pd.DataFrame(rows_to_add)], ignore_index=True)
                params_added += len(rows_to_add)
        # Remove the legacy key so it doesn't conflict with defaults below
        df = df[df["Parameter"] != "post_zarr_pyramid"]
        existing_params_set = set(df["Parameter"])

    # Add missing parameters from defaults (a project CSV gets a CHANGED_DEFAULTS row here, with the new default:
    # name the change now, because the loader that runs after the migration will find the row present)
    _warn_changed_defaults(csv_path, {str(name): "" for name in existing_params_set})
    for default_param in DEFAULT_PARAMS:
        if default_param["Parameter"] not in existing_params_set:
            new_row = pd.DataFrame([default_param])
            df = pd.concat([df, new_row], ignore_index=True)
            params_added += 1

    # Sort by stage order, then alphabetically within stage
    stage_order = {
        "io": 0,
        "metadata": 1,
        "load_data": 2,
        "debug": 3,
        "preprocessing": 4,
        "denoise": 5,
        "segment": 6,
        "track": 7,
        "features": 8,
        "classification": 9,
        "visualization": 10,
        "postprocess": 11,
        "pipeline": 12,
        "state": 13,
        "general": 14,
        "custom": 15,
    }
    df["_stage_order"] = df["Stage"].map(lambda s: stage_order.get(s, 99))
    df = df.sort_values(["_stage_order", "Parameter"]).drop(columns=["_stage_order"])

    records = df.to_dict(orient="records")

    # A migration that changed nothing must not rewrite the file. Every
    # `bfs batch` run migrates the project config at startup, so an
    # unconditional write meant each run mutated the tuned CSV and dropped
    # another timestamped backup beside it — and, when several runs start at
    # once (`--num-shards`), left a window where the file on disk was
    # incomplete. Healing an old config is worth a write; re-saving an
    # already-current one is not.
    # Order-insensitive: the GUI appends new rows and migration sorts by stage, so an order-only
    # difference rewrote the file (and dropped a dated copy beside it) on every project open.
    _after = pd.DataFrame(records).reindex(columns=PARAMS_COLUMNS).astype(str).to_dict(orient="records")
    if sorted(map(_row_key, _after)) == sorted(map(_row_key, _before)):
        return (stages_updated, duplicates_removed, params_added)

    # No timestamped copy: it would hold the migrated content, identical to the file itself, and a
    # stack of dated processing_parameters_*.csv files is easy to mistake for saved settings.
    save_params_csv(csv_path, records, backup=False)
    return (stages_updated, duplicates_removed, params_added)


def get_param(params: dict[str, str], name: str, default: Any) -> Any:
    """Get parameter with type conversion."""
    if name not in params:
        return default
    val = params[name]
    if val == "":
        return default
    try:
        if isinstance(default, bool):
            normalized = str(val).strip().lower()
            if normalized in ("true", "1", "yes"):
                return True
            if normalized in ("false", "0", "no"):
                return False
            # Unrecognized boolean string (e.g. typo) falls back to default
            # rather than silently disabling the flag.
            return default
        if isinstance(default, int):
            return int(float(val))
        if isinstance(default, float):
            return float(val)
        return val
    except Exception:
        return default


def get_scale_factor(scale_str: str) -> float:
    """Convert '2x' to 2.0, '0.5x' to 0.5, etc.

    A cell that is not a number keeps the documented 1.0 fall-back -- including
    "nan"/"inf", which ``float`` accepts without raising. A non-finite factor is
    not a resize: it survives an ``export_scale > 0`` check and then reaches
    the frame resize as a meaningless size.
    """
    if not scale_str:
        return 1.0
    scale_str = str(scale_str).lower().strip()
    # At most ONE trailing suffix: replacing every "x" turned "2x3" into 23.0 --
    # a 23x resize from a cell that is not a scale at all -- and "x2" into 2.0.
    if scale_str.endswith("x"):
        scale_str = scale_str[:-1].strip()
    try:
        value = float(scale_str)
    except ValueError:
        return 1.0
    return value if math.isfinite(value) else 1.0


def parse_z_range(z_range: str) -> tuple[int, int] | None:
    """Parse a ``"10-50"`` Z range cell into inclusive (start, end) indices.

    Returns None for a blank cell, meaning "project the whole stack". Ordering
    and bounds are checked by the request that holds the parsed value; this only
    rejects text that is not a range at all.
    """
    text = str(z_range or "").strip()
    if not text:
        return None
    match = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", text)
    if not match:
        raise ValueError(
            f"proj_z_range is {text!r}, but it must look like '10-50' (two whole numbers "
            f"separated by a dash), or be empty to project the whole stack. Set proj_z_range "
            f"in configs/processing_parameters.csv."
        )
    return (int(match.group(1)), int(match.group(2)))


def parse_channel_filter(value: object) -> set[int] | None:
    """Parse a channel selection such as ``channels_to_process`` into a set of channel indices.

    The rule raw extraction and TIFF staging apply, shared by the skip checks, the
    dual nuclei injection and the preflight so they cannot disagree:
      * Returns ``None`` for empty-string or "all" — no channel filter (process all
        channels). This preserves the CLI/CSV contract where a missing value means "all".
      * Returns an empty ``set()`` ONLY for the explicit ``"none"`` sentinel (emitted by
        the UI when the user clears the selection) — process no channels.
      * Returns the comma-separated indices otherwise (``[0, 3]`` brackets allowed);
        falls back to ``None`` on unparseable input such as ``C3`` or ``0;3``.
    """
    text = str(value).strip().strip("[]")
    if text.lower() == "none":
        return set()
    if not text or text.lower() == "all":
        return None
    try:
        return {int(c.strip()) for c in text.split(",") if c.strip()}
    except ValueError:
        return None


def _channel_index(value: object) -> int | None:
    """A channel index from a CSV cell, accepting a spreadsheet's ``1.0``; None for anything else.

    Unlike ``get_param``'s ``int(float(...))``, a non-integer such as ``0.5`` is no channel, not C0.
    """
    try:
        number = float(str(value).strip())
    except ValueError:
        return None
    return int(number) if number.is_integer() else None


def dual_nuclei_channels(params: dict[str, str]) -> tuple[int, int] | None:
    """``(primary, secondary)`` when dual nuclei mode is enabled with two distinct nuclei channels, else None.

    The one reading of the two channels shared by the channel-list injection, the merge, the merged
    index and the preflight, so they reach the same decision for every value.
    """
    if not get_param(params, "nuclei_merge_enabled", False):
        return None
    primary = _channel_index(params.get("nuclei_channel_index"))
    secondary = _channel_index(params.get("nuclei_channel_index_secondary"))
    if primary is None or secondary is None or primary < 0 or secondary < 0 or primary == secondary:
        return None
    return primary, secondary


def resolve_merged_nuclei_channel_index(params: dict[str, str]) -> int | None:
    """Return the synthetic merged nuclei channel index, or None when not applicable.

    In dual nuclei mode preprocessing sums both nuclei channels into a synthetic
    channel. Segmentation and tracking must run on that channel — a single pass
    over the merged signal — rather than on ``nuclei_channel_index`` (which stays
    pointed at the primary channel for per-channel intensity features and
    classification).

    Returns None when dual nuclei mode is not configured, so a stale value can
    never misroute a single-nuclei run.

    Otherwise the index is derived as the first virtual slot above the real
    channels, skipping the two slots label-free prediction claims
    (``channel_count`` and ``channel_count + 1``) when it is enabled, so the two
    virtual-channel schemes cannot land on the same index. Deriving (rather than
    requiring the recorded value) is what lets ``bfs batch`` route segmentation to
    the merged channel, since it runs each stage in a separate pass and never
    carries preprocessing's result into the segment stage.

    An index recorded by a previous run in ``merged_nuclei_channel_index`` wins
    over the derived one — that keeps re-runs on the channel whose merged TIFFs
    already exist — but ONLY while it still sits at or above the derived bound. A
    recorded index below it names a real (or label-free-reserved) channel, which
    happens when the channel layout grew after the value was written; honoring it
    would make the merge treat that channel's existing TIFFs as already-merged
    output and segment unrelated signal as nuclei.
    """
    channels = dual_nuclei_channels(params)
    if channels is None:
        return None
    primary, secondary = channels
    channel_count = get_param(params, "channel_count", 0)
    merged = max(
        channel_count + (2 if get_param(params, "label_free_enabled", False) else 0),
        primary + 1,
        secondary + 1,
    )
    recorded = get_param(params, "merged_nuclei_channel_index", -1)
    if isinstance(recorded, int) and recorded >= merged:
        return recorded
    return merged


def update_params_in_csv(
    csv_path: Path,
    updates: dict[str, str],
    remove_prefix: str | None = None,
    stage_hint: str | None = None,
    backup: bool = False,
) -> dict[str, str]:
    """Update specific parameters in CSV file."""
    if not csv_path.exists():
        # Create with defaults first
        ensure_default_params(csv_path)

    df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
    _validate_params_columns(df, csv_path)

    # Remove rows matching prefix pattern if specified
    if remove_prefix:
        pattern = re.compile(rf"^{re.escape(remove_prefix)}\d+_name$")
        df = df[~df["Parameter"].apply(lambda x: bool(pattern.match(str(x))))]

    # Update or add parameters
    for param_name, new_value in updates.items():
        mask = df["Parameter"] == param_name
        if mask.any():
            df.loc[mask, "Value"] = new_value
        else:
            new_row = pd.DataFrame(
                [
                    {
                        "Parameter": param_name,
                        "Value": new_value,
                        "Stage": stage_hint or "general",
                        "Description": f"Auto-updated: {param_name}",
                    }
                ]
            )
            df = pd.concat([df, new_row], ignore_index=True)

    # Reorder to match DEFAULT_PARAMS order for consistency. Non-default keys
    # sort lexicographically after the canonical block; using hash() here would
    # produce non-deterministic CSV diffs across Python interpreter starts.
    default_order = {p["Parameter"]: i for i, p in enumerate(DEFAULT_PARAMS)}
    max_order = len(DEFAULT_PARAMS)
    df["_sort_order"] = df["Parameter"].map(lambda x: default_order.get(x, max_order))
    df = df.sort_values(["_sort_order", "Parameter"], kind="stable").drop(columns=["_sort_order"])

    save_params_csv(csv_path, df.to_dict(orient="records"), backup=backup)
    return load_params_csv(csv_path)
