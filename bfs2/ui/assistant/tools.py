"""The tools Claude calls to set up and run a BFS2 project.

Claude translates and explains; it does not measure. Every figure it may quote
comes from here: file metadata, the parameter registry, a tuning sweep's scores,
the tracking auto-tuner's estimates or a stage's outputs. Parameter changes are
recorded as proposals the user approves on Home (see ``session.py``); runs go
through ``bfs batch`` in a subprocess registered as a background job, so they
outlive the Claude request and the browser tab and show in the sidebar.

The setup, run and memory tools are defined here; the analysis themes add theirs in their own
mixin files, which ``AssistantTools`` is composed from (``tool_base``).

Nothing here calls Streamlit: the tools run on the MCP server's worker threads.
"""

from __future__ import annotations

import csv
import enum
import functools
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Collection, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple

import pandas as pd
from pydantic import BaseModel, Field

from bfs2.adapters.params_adapter import PREPROCESSING_STEPS, preprocessing_steps_enabled
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.param_resolution import PARAM_DEPENDENCIES, resolve_dependent_params, ui_metadata
from bfs2.config.preflight import PreflightReport, cuda_available, preflight
from bfs2.config.stages import PIPELINE_STAGES
from bfs2.recipes import (
    RECIPE_PARAM,
    RUN_ID_ENV,
    MemoryStore,
    current_env,
    describe_fingerprint,
    env_changes,
    env_warning,
    fingerprint_from_metadata,
    measure_qc,
    params_digest,
    qc_failures,
    recipe_differences,
    shipped_guidance,
)
from bfs2.ui.streamlit_app.background_jobs import (
    JobAlreadyRunning,
    JobState,
    get_job,
    jobs_for_project,
    pipeline_run,
    start_job,
)
from bfs2.ui.streamlit_app.setting_tabs import page_tabs, setting_tab

from .analysis_guide import GuideTools
from .batch_tools import BatchTools
from .data_tools import DataTools
from .notes import Scope as NoteScope
from .notes import add_note, remove_note
from .plot_tools import PlotTools
from .project import (
    PARAMS_RELPATH,
    carry_file_list,
    check_project_folder,
    create_project,
    prepared_differences,
    project_folder_for_data,
    project_unchosen,
)
from .results import plugin_summaries, read_table, tracking_summary
from .session import AssistantSession
from .tool_base import structured_errors
from .viewer_tools import ViewerTools

logger = logging.getLogger(__name__)

Stage = Literal["preprocess", "segment", "features", "classify", "profiling", "track", "plugins", "postprocess"]
Page = Literal[
    "home",
    "load_data",
    "preprocessing",
    "segmentation",
    "features",
    "classification",
    "profiling",
    "tracking",
    "plugins",
    "postprocessing",
    "visualization",
    "pipeline",
]
JobKind = Literal["run", "tune", "preprocess", "autotune"]
#: Jobs the pages start (``stage_jobs.JOB_PAGES``); a test keeps the two in step.
PageJob = Literal[
    "preprocessing",
    "denoise_profile",
    "segmentation",
    "structure_segmentation",
    "features",
    "tracking",
    "auto_tuning",
    "plugins",
    "classifier_training",
    "classifier_prediction",
    "classifier_benchmark",
    "profiling",
    "zarr_conversion",
    "network_copy",
    "manifest_generation",
    "postprocessing",
    "pipeline_classify",
    "pipeline_profiling",
    "pipeline_plugins",
    "pipeline_postprocess",
    "qc_report",
]
Button = Literal[
    "load_preview",
    "calculate_crop",
    "calculate_crop_all_scenes",
    "crop_this_file",
    "crop_all_files",
    "run_pipeline",
    "stop_pipeline",
    "load_pipeline_file_list",
    "run_preprocessing",
    "stop_preprocessing",
    "optimize_contrast",
    "analyze_preprocessing_inputs",
    "analyze_preprocessing_outputs",
    "profile_denoise",
    "generate_alignment_matrix",
    "generate_label_free_stats",
    "run_segmentation",
    "stop_segmentation",
    "run_structure_segmentation",
    "run_features",
    "stop_features",
    "compute_feature_curve",
    "train_classifier",
    "evaluate_classifier",
    "predict_cells",
    "run_tracking",
    "stop_tracking",
    "auto_tune_tracking",
    "estimate_search_radius",
    "analyze_tracking_refinements",
    "run_plugins",
    "stop_plugins",
    "convert_to_omezarr",
    "stop_conversion",
    "generate_manifest",
    "run_all_postprocessing",
    "load_visualize_preview",
    "save_and_mark_complete",
    "save_crop_table",
    "preview_tiff_parse",
    "apply_tiff_configuration",
    "reconfigure_tiff_folder",
    "reset_tiff_voxel",
    "scan_directory",
    "rescan_directory",
    "load_selected_file_list",
    "select_all_files",
    "deselect_all_files",
    "validate_files",
    "crop_all_listed_files",
    "save_file_table",
    "save_and_mark_file_list_complete",
    "select_all_scenes",
    "deselect_all_scenes",
    "apply_scene_selection",
    "apply_scenes_to_all_files",
    "show_crop_histogram",
    "show_file_crop_histogram",
    "scan_project_preprocessing",
    "load_label_free_stats",
    "apply_raw_max_p99",
    "apply_raw_max_p999",
    "apply_raw_max_max",
    "apply_raw_max_tile",
    "save_input_histogram",
    "save_output_histogram",
    "apply_out_min_min",
    "apply_out_min_zero",
    "apply_out_min_mode",
    "apply_out_max_max",
    "apply_out_max_p999",
    "save_float_output_histogram",
    "apply_float_out_min_mode",
    "apply_float_out_min_tile",
    "apply_float_out_max_p99",
    "apply_float_out_max_max",
    "apply_float_out_max_tile",
    "scan_project_segmentation",
    "scan_project_features",
    "scan_project_classification",
    "add_annotation_class",
    "toggle_sample_data",
    "build_pooled_training_set",
    "apply_pool_tag",
    "disable_pool",
    "disable_unavailable_pool",
    "save_pooled_model",
    "save_classification_settings",
    "apply_autotune_all",
    "apply_autotune_high_confidence",
    "apply_all_refinements",
    "save_scene_selection",
    "scan_pipeline_directory",
    "apply_pipeline_preset",
    "select_full_pipeline",
    "select_seg_track_steps",
    "select_features_only_steps",
    "save_pipeline_parameters",
    "refresh_pipeline_status",
    "rescan_zarr_network",
    "save_napari_template",
    "export_annotations_for_training",
    "add_napari_class",
    "export_visualization",
    "generate_figure",
]

#: Buttons Claude may press: name -> (page, widget key). Each key's button also reads
#: ``pressed_by_assistant`` (``assistant_panel``; ``ui_kit.run_bar`` does it for its Run and Stop);
#: a test checks the binding in the page source. Buttons that only write settings (presets, "apply
#: suggestions") are left out: Claude changes settings with bfs_propose_params, so each change is
#: listed with its reason and Undo. So are buttons that delete, publish outside the project or
#: rewrite outputs in place, and those that open desktop windows.
BUTTONS: dict[str, tuple[str, str]] = {
    "load_preview": ("load_data", "load_preview_btn"),
    "calculate_crop": ("load_data", "calc_crop_btn"),
    "calculate_crop_all_scenes": ("load_data", "calc_crop_all_btn"),
    "crop_this_file": ("load_data", "csv_calc_crop_btn"),
    "crop_all_files": ("load_data", "csv_crop_all_btn"),
    "run_pipeline": ("pipeline", "pipeline_run_btn"),
    "stop_pipeline": ("pipeline", "pipeline_stop_btn"),
    "load_pipeline_file_list": ("pipeline", "load_csv_paths"),
    "run_preprocessing": ("preprocessing", "run_preproc_btn"),
    "stop_preprocessing": ("preprocessing", "stop_preproc"),
    "optimize_contrast": ("preprocessing", "optimize_contrast_per_plate_btn"),
    "analyze_preprocessing_inputs": ("preprocessing", "analyze_input_btn"),
    "analyze_preprocessing_outputs": ("preprocessing", "analyze_output_btn"),
    "profile_denoise": ("preprocessing", "denoise_profile_run"),
    "generate_alignment_matrix": ("preprocessing", "generate_alignment_btn"),
    "generate_label_free_stats": ("preprocessing", "lf_generate_stats_btn"),
    "run_segmentation": ("segmentation", "run_seg"),
    "stop_segmentation": ("segmentation", "stop_seg"),
    "run_structure_segmentation": ("segmentation", "run_structure_seg"),
    "run_features": ("features", "run_feat"),
    "stop_features": ("features", "stop_feat"),
    "compute_feature_curve": ("classification", "cls_compute_feature_curve"),
    "train_classifier": ("classification", "cls_train_button"),
    "evaluate_classifier": ("classification", "cls_evaluate_button"),
    "predict_cells": ("classification", "cls_predict_button"),
    "run_tracking": ("tracking", "run_track"),
    "stop_tracking": ("tracking", "stop_track"),
    "auto_tune_tracking": ("tracking", "autotune_run_btn"),
    "estimate_search_radius": ("tracking", "track_estimate_radius_btn"),
    "analyze_tracking_refinements": ("tracking", "track_refine_btn"),
    "run_plugins": ("plugins", "run_plugin_btn"),
    "stop_plugins": ("plugins", "stop_plugin_btn"),
    "convert_to_omezarr": ("postprocessing", "btn_convert_zarr"),
    "stop_conversion": ("postprocessing", "btn_stop_convert_zarr"),
    "generate_manifest": ("postprocessing", "btn_gen_manifest"),
    "run_all_postprocessing": ("postprocessing", "btn_run_all_postproc"),
    "load_visualize_preview": ("visualization", "viz_preview_btn"),
    "save_and_mark_complete": ("load_data", "mark_load_complete"),
    "save_crop_table": ("load_data", "single_path_save_csv_btn"),
    "preview_tiff_parse": ("load_data", "re:^tiff_preview_.*$"),
    "apply_tiff_configuration": ("load_data", "re:^tiff_apply_.*$"),
    "reconfigure_tiff_folder": ("load_data", "re:^tiff_folder_reconfig_.*$"),
    "reset_tiff_voxel": ("load_data", "re:^tiff_folder_reset_voxel_.*$"),
    "scan_directory": ("load_data", "scan_dir_btn"),
    "rescan_directory": ("load_data", "rescan_btn"),
    "load_selected_file_list": ("load_data", "load_selected_csv_btn"),
    "select_all_files": ("load_data", "sel_all"),
    "deselect_all_files": ("load_data", "desel_all"),
    "validate_files": ("load_data", "validate"),
    "crop_all_listed_files": ("load_data", "crop_all_btn"),
    "save_file_table": ("load_data", "file_table_save_csv_btn"),
    "save_and_mark_file_list_complete": ("load_data", "mark_complete"),
    "select_all_scenes": ("load_data", "re:^.*scene_sel_all$"),
    "deselect_all_scenes": ("load_data", "re:^.*scene_desel_all$"),
    "apply_scene_selection": ("load_data", "re:^.*apply_scene_sel$"),
    "apply_scenes_to_all_files": ("load_data", "re:^csv_apply_scene_all_.*$"),
    "show_crop_histogram": ("load_data", "show_crop_histogram"),
    "show_file_crop_histogram": ("load_data", "csv_show_crop_histogram"),
    "scan_project_preprocessing": ("preprocessing", "scan_project_preproc"),
    "load_label_free_stats": ("preprocessing", "lf_load_stats_btn"),
    "apply_raw_max_p99": ("preprocessing", "re:^apply_input_p99_ch.*$"),
    "apply_raw_max_p999": ("preprocessing", "re:^apply_input_p999_ch.*$"),
    "apply_raw_max_max": ("preprocessing", "re:^apply_input_max_ch.*$"),
    "apply_raw_max_tile": ("preprocessing", "re:^apply_input_tile_ch.*$"),
    "save_input_histogram": ("preprocessing", "re:^save_input_plot_ch.*$"),
    "save_output_histogram": ("preprocessing", "re:^save_output_plot_ch.*$"),
    "apply_out_min_min": ("preprocessing", "re:^apply_outmin_min_ch.*$"),
    "apply_out_min_zero": ("preprocessing", "re:^apply_outmin_0_ch.*$"),
    "apply_out_min_mode": ("preprocessing", "re:^apply_outmin_mode_ch.*$"),
    "apply_out_max_max": ("preprocessing", "re:^apply_outmax_max_ch.*$"),
    "apply_out_max_p999": ("preprocessing", "re:^apply_outmax_p999_ch.*$"),
    "save_float_output_histogram": ("preprocessing", "re:^save_.*_outplot_ch.*$"),
    "apply_float_out_min_mode": ("preprocessing", "re:^apply_.*_outmin_mode_ch.*$"),
    "apply_float_out_min_tile": ("preprocessing", "re:^apply_.*_outmin_tile_ch.*$"),
    "apply_float_out_max_p99": ("preprocessing", "re:^apply_.*_outmax_p99_ch.*$"),
    "apply_float_out_max_max": ("preprocessing", "re:^apply_.*_outmax_max_ch.*$"),
    "apply_float_out_max_tile": ("preprocessing", "re:^apply_.*_outmax_tile_ch.*$"),
    "scan_project_segmentation": ("segmentation", "scan_project_seg"),
    "scan_project_features": ("features", "scan_project_feat"),
    "scan_project_classification": ("classification", "scan_project_cls"),
    "add_annotation_class": ("classification", "cls_add_class"),
    "toggle_sample_data": ("classification", "cls_toggle_sample_data"),
    "build_pooled_training_set": ("classification", "cls_pool_build"),
    "apply_pool_tag": ("classification", "cls_pool_apply_tag"),
    "disable_pool": ("classification", "cls_pool_disable"),
    "disable_unavailable_pool": ("classification", "cls_pool_disable_unavail"),
    "save_pooled_model": ("classification", "cls_pool_save"),
    "save_classification_settings": ("classification", "cls_save_settings"),
    "apply_autotune_all": ("tracking", "autotune_apply_all"),
    "apply_autotune_high_confidence": ("tracking", "autotune_apply_high"),
    "apply_all_refinements": ("tracking", "refine_apply_all"),
    "save_scene_selection": ("pipeline", "save_selection"),
    "scan_pipeline_directory": ("pipeline", "scan_dir_btn"),
    "apply_pipeline_preset": ("pipeline", "pipeline_preset_apply"),
    "select_full_pipeline": ("pipeline", "pipeline_steps_full"),
    "select_seg_track_steps": ("pipeline", "pipeline_steps_seg_track"),
    "select_features_only_steps": ("pipeline", "pipeline_steps_features"),
    "save_pipeline_parameters": ("pipeline", "save_params_pipeline"),
    "refresh_pipeline_status": ("pipeline", "pipeline_refresh_status"),
    "rescan_zarr_network": ("visualization", "viz_zarr_rescan"),
    "save_napari_template": ("visualization", "viz_save_template"),
    "export_annotations_for_training": ("visualization", "viz_export_annotations"),
    "add_napari_class": ("visualization", "viz_add_class"),
    "export_visualization": ("visualization", "viz_export_btn"),
    "generate_figure": ("visualization", "viz_figure_btn"),
}

#: Buttons on a tab: name -> (the page's st.tabs key, tab label). The tab opens before the click,
#: so the user sees the run's progress (a stage's progress is drawn where its button is).
BUTTON_TABS: dict[str, tuple[str, str]] = {
    "run_pipeline": ("pipeline_tab", "Run Pipeline"),
    "stop_pipeline": ("pipeline_tab", "Run Pipeline"),
    "load_pipeline_file_list": ("pipeline_tab", "Data Selection"),
    "optimize_contrast": ("preprocessing_tab", "Denoise"),
    "analyze_preprocessing_inputs": ("preprocessing_tab", "Denoise"),
    "analyze_preprocessing_outputs": ("preprocessing_tab", "Denoise"),
    "profile_denoise": ("preprocessing_tab", "Denoise"),
    "generate_alignment_matrix": ("preprocessing_tab", "Denoise"),
    "generate_label_free_stats": ("preprocessing_tab", "Label-Free Prediction"),
    "run_structure_segmentation": ("segment_tab", "Structure Segmentation"),
    "compute_feature_curve": ("classification_tab", "Train Model"),
    "train_classifier": ("classification_tab", "Train Model"),
    "evaluate_classifier": ("classification_tab", "Train Model"),
    "predict_cells": ("classification_tab", "Predict"),
    "estimate_search_radius": ("track_tab", "Linking"),
    "load_visualize_preview": ("visualize_tab", "Quick Preview"),
    "load_label_free_stats": ("preprocessing_tab", "Label-Free Prediction"),
    "apply_raw_max_p99": ("preprocessing_tab", "Denoise"),
    "apply_raw_max_p999": ("preprocessing_tab", "Denoise"),
    "apply_raw_max_max": ("preprocessing_tab", "Denoise"),
    "apply_raw_max_tile": ("preprocessing_tab", "Denoise"),
    "save_input_histogram": ("preprocessing_tab", "Denoise"),
    "save_output_histogram": ("preprocessing_tab", "Denoise"),
    "apply_out_min_min": ("preprocessing_tab", "Denoise"),
    "apply_out_min_zero": ("preprocessing_tab", "Denoise"),
    "apply_out_min_mode": ("preprocessing_tab", "Denoise"),
    "apply_out_max_max": ("preprocessing_tab", "Denoise"),
    "apply_out_max_p999": ("preprocessing_tab", "Denoise"),
    "add_annotation_class": ("classification_tab", "Annotation Template"),
    "toggle_sample_data": ("classification_tab", "Training Data"),
    "save_pooled_model": ("classification_tab", "Pool Projects"),
    "save_classification_settings": ("classification_tab", "Model Management"),
    "save_scene_selection": ("pipeline_tab", "Data Selection"),
    "scan_pipeline_directory": ("pipeline_tab", "Data Selection"),
    "select_full_pipeline": ("pipeline_tab", "Pipeline Steps"),
    "select_seg_track_steps": ("pipeline_tab", "Pipeline Steps"),
    "select_features_only_steps": ("pipeline_tab", "Pipeline Steps"),
    "save_pipeline_parameters": ("pipeline_tab", "Run Pipeline"),
    "refresh_pipeline_status": ("pipeline_tab", "Progress"),
    "rescan_zarr_network": ("visualize_tab", "Napari Viewer"),
    "save_napari_template": ("visualize_tab", "Napari Viewer"),
    "export_annotations_for_training": ("visualize_tab", "Napari Viewer"),
    "add_napari_class": ("visualize_tab", "Napari Viewer"),
    "export_visualization": ("visualize_tab", "Export"),
    "generate_figure": ("visualize_tab", "Figures"),
}

#: When a page draws (and enables) each button, for the not_shown and failed reports.
BUTTON_SHOWN_WHEN: dict[str, str] = {
    "load_preview": "a file is loaded and a channel is selected",
    "calculate_crop": "single-file mode with crop enabled",
    "calculate_crop_all_scenes": "single-file mode with crop enabled and several scenes",
    "crop_this_file": "file-list mode with crop enabled",
    "crop_all_files": "file-list mode with crop enabled",
    "run_pipeline": "always, once a project is open",
    "stop_pipeline": "always, once a project is open",
    "load_pipeline_file_list": "input_mode is 'CSV File of Paths' and csv_filepath names an existing file",
    "run_preprocessing": "raw is set or preprocessed outputs exist; enabled when a preprocessing step is on",
    "stop_preprocessing": "the run row is shown (raw set or preprocessed outputs exist)",
    "optimize_contrast": "denoise is on with the Constant Rescaling recast",
    "analyze_preprocessing_inputs": "denoise is on with the Constant Rescaling recast and its input folder exists",
    "analyze_preprocessing_outputs": "denoise is on with the Constant Rescaling recast and denoised outputs exist",
    "profile_denoise": "denoise is on (Denoise tab, profile section)",
    "generate_alignment_matrix": "denoise is on with channel alignment and a bead stack set",
    "generate_label_free_stats": "label-free prediction is on and raw is set",
    "run_segmentation": "always, once a project is open",
    "stop_segmentation": "always, once a project is open",
    "run_structure_segmentation": "structure segmentation is on (Structure Segmentation tab)",
    "run_features": "masks exist; enabled when there is something to measure",
    "stop_features": "masks exist",
    "compute_feature_curve": "annotated training data is loaded (Train Model tab)",
    "train_classifier": "annotated training data is loaded (Train Model tab)",
    "evaluate_classifier": "annotated training data is loaded (Train Model tab)",
    "predict_cells": "a trained model and feature tables exist (Predict tab)",
    "run_tracking": "always, once a project is open",
    "stop_tracking": "always, once a project is open",
    "auto_tune_tracking": "the Auto-Tune section is shown (masks exist)",
    "estimate_search_radius": "track_masks_folder is set (Linking tab)",
    "analyze_tracking_refinements": "a finished tracking result exists",
    "run_plugins": "at least one plugin is selected; enabled when its settings validate",
    "stop_plugins": "at least one plugin is selected",
    "convert_to_omezarr": "TIFF outputs to convert exist",
    "stop_conversion": "TIFF outputs to convert exist",
    "generate_manifest": "outputs to package exist",
    "run_all_postprocessing": "outputs to package exist",
    "load_visualize_preview": "an image or mask source is available (Quick Preview tab)",
    "save_and_mark_complete": "single-file mode with a file loaded",
    "save_crop_table": "single-file mode once crop dimensions are calculated",
    "preview_tiff_parse": "the input is a TIFF folder still being set up",
    "apply_tiff_configuration": "the input is a TIFF folder still being set up",
    "reconfigure_tiff_folder": "the input is a configured TIFF folder",
    "reset_tiff_voxel": "the input is a configured TIFF folder",
    "scan_directory": "input_mode is the directory scan",
    "rescan_directory": "input_mode is the directory scan and a scan ran",
    "load_selected_file_list": "input_mode is 'CSV File of Paths' and a file-list CSV is chosen",
    "select_all_files": "a file list or directory scan is loaded",
    "deselect_all_files": "a file list or directory scan is loaded",
    "validate_files": "a file list or directory scan is loaded",
    "crop_all_listed_files": "a file list or directory scan is loaded; enabled with crop on",
    "save_file_table": "a file list or directory scan is loaded",
    "save_and_mark_file_list_complete": "a file list or directory scan is loaded",
    "select_all_scenes": "the file inspected has several scenes",
    "deselect_all_scenes": "the file inspected has several scenes",
    "apply_scene_selection": "the file inspected has several scenes",
    "apply_scenes_to_all_files": "file-list mode and the file inspected has several scenes",
    "show_crop_histogram": "single-file mode with crop enabled",
    "show_file_crop_histogram": "file-list mode with crop enabled",
    "scan_project_preprocessing": "always, once a project is open",
    "load_label_free_stats": "label-free prediction is on; enabled once its outputs exist",
    "apply_raw_max_p99": "denoise is on with the Constant Rescaling recast and the input histogram was analyzed",
    "apply_raw_max_p999": "denoise is on with the Constant Rescaling recast and the input histogram was analyzed",
    "apply_raw_max_max": "denoise is on with the Constant Rescaling recast and the input histogram was analyzed",
    "apply_raw_max_tile": "denoise is on with the Constant Rescaling recast and the input histogram was analyzed with tile statistics",
    "save_input_histogram": "the input histogram was analyzed (Constant Rescaling)",
    "save_output_histogram": "the output histogram was analyzed (Constant Rescaling)",
    "apply_out_min_min": "the output histogram was analyzed (Constant Rescaling)",
    "apply_out_min_zero": "the output histogram was analyzed (Constant Rescaling)",
    "apply_out_min_mode": "the output histogram was analyzed (Constant Rescaling) and found a mode",
    "apply_out_max_max": "the output histogram was analyzed (Constant Rescaling)",
    "apply_out_max_p999": "the output histogram was analyzed (Constant Rescaling)",
    "save_float_output_histogram": "a float output histogram was analyzed (Denoise or Label-Free tab)",
    "apply_float_out_min_mode": "a float output histogram was analyzed and found a mode",
    "apply_float_out_min_tile": "a float output histogram was analyzed with tile statistics",
    "apply_float_out_max_p99": "a float output histogram was analyzed",
    "apply_float_out_max_max": "a float output histogram was analyzed",
    "apply_float_out_max_tile": "a float output histogram was analyzed with tile statistics",
    "scan_project_segmentation": "always, once a project is open",
    "scan_project_features": "always, once a project is open",
    "scan_project_classification": "always, once a project is open",
    "add_annotation_class": "always (set cls_new_class_input first)",
    "toggle_sample_data": "a features file is chosen",
    "build_pooled_training_set": "the run catalog lists runs to pool (cls_selected_runs_widget)",
    "apply_pool_tag": "the run catalog lists runs to pool (set cls_pool_save_tag first)",
    "disable_pool": "the run catalog lists runs to pool",
    "disable_unavailable_pool": "the pool is on but the run catalog is unavailable",
    "save_pooled_model": "a pooled model was trained (set cls_pool_model_name first)",
    "save_classification_settings": "always, once a project is open",
    "apply_autotune_all": "auto-tune results are shown",
    "apply_autotune_high_confidence": "auto-tune results are shown",
    "apply_all_refinements": "refinement analysis results are shown",
    "save_scene_selection": "input_mode is 'CSV File of Paths' with a file list loaded",
    "scan_pipeline_directory": "the Pipeline page's input is a directory scan",
    "apply_pipeline_preset": "a saved preset exists (pick it with the preset selectbox first)",
    "select_full_pipeline": "always, once a project is open",
    "select_seg_track_steps": "always, once a project is open",
    "select_features_only_steps": "always, once a project is open",
    "save_pipeline_parameters": "always, once a project is open",
    "refresh_pipeline_status": "always, once a project is open",
    "rescan_zarr_network": "OME-Zarr stores are on a network path",
    "save_napari_template": "always, once a project is open",
    "export_annotations_for_training": "an annotation file is chosen",
    "add_napari_class": "always (set viz_new_class_input first)",
    "export_visualization": "an image or mask source is available",
    "generate_figure": "an image or mask source is available",
}

#: Buttons that save settings themselves (an Apply, a preset, a Save): what they saved is listed on its
#: page with Undo, or waits for approval on Home while auto-apply is off.
SETTINGS_BUTTONS: frozenset[str] = frozenset(
    {
        "save_and_mark_complete",
        "save_crop_table",
        "apply_tiff_configuration",
        "reconfigure_tiff_folder",
        "reset_tiff_voxel",
        "scan_directory",
        "rescan_directory",
        "load_selected_file_list",
        "crop_all_listed_files",
        "save_and_mark_file_list_complete",
        "apply_scene_selection",
        "apply_scenes_to_all_files",
        "load_label_free_stats",
        "apply_raw_max_p99",
        "apply_raw_max_p999",
        "apply_raw_max_max",
        "apply_raw_max_tile",
        "apply_out_min_min",
        "apply_out_min_zero",
        "apply_out_min_mode",
        "apply_out_max_max",
        "apply_out_max_p999",
        "apply_float_out_min_mode",
        "apply_float_out_min_tile",
        "apply_float_out_max_p99",
        "apply_float_out_max_max",
        "apply_float_out_max_tile",
        "build_pooled_training_set",
        "disable_pool",
        "disable_unavailable_pool",
        "save_classification_settings",
        "apply_autotune_all",
        "apply_autotune_high_confidence",
        "apply_all_refinements",
        "save_scene_selection",
        "scan_pipeline_directory",
        "apply_pipeline_preset",
        "select_full_pipeline",
        "select_seg_track_steps",
        "select_features_only_steps",
        "save_pipeline_parameters",
    }
)


class ToolButton(NamedTuple):
    """A button only a tool presses (``ToolMixin.press_tool_button``), never ``bfs_press_button``."""

    page: str
    #: The widget key, or the ``re:`` pattern of a key the page draws once per tab (it names the tab's session).
    key: str
    #: (``st.tabs`` key, tab label) the button sits on, if any.
    tab: tuple[str, str] | None
    shown_when: str


#: Buttons that open desktop windows are not in BUTTONS: opening one is the user's decision. The tool
#: that opens one presses it here, only once the user's message asked for it. Each key's button reads
#: ``pressed_by_assistant`` like BUTTONS' (a test checks the binding in the page source).
TOOL_BUTTONS: dict[str, ToolButton] = {
    "open_data_viewer": ToolButton(
        "visualization",
        "re:^dv_open_.*$",
        ("visualize_tab", "Napari Viewer"),
        "the Data Viewer checkbox (viz_enable_data_viewer) is on and the project has a features table",
    ),
}

#: Page Run buttons that start pipeline stages: they pass the same start-of-stage checks and overwrite
#: question as bfs_run_pipeline before Claude presses them. run_pipeline runs the ticked steps.
RUN_BUTTON_STAGES: dict[str, tuple[str, ...]] = {
    "run_preprocessing": ("preprocess",),
    "run_segmentation": ("segment",),
    "run_features": ("features",),
    "run_tracking": ("track",),
    "run_plugins": ("plugins",),
    "run_all_postprocessing": ("postprocess",),
}

#: Buttons whose run can replace published OME-Zarr stores (post_overwrite) or copy outputs to
#: post_network_base (Run All's network copy, the manifests' copy, the pipeline's postprocess stage).
_OVERWRITING_BUTTONS = frozenset({"convert_to_omezarr", "run_all_postprocessing", "run_pipeline"})
_NETWORK_COPY_BUTTONS = frozenset({"run_all_postprocessing", "run_pipeline", "generate_manifest"})

#: How long bfs_press_button waits for a BFS tab to draw the button (the tab polls every 2 s).
PRESS_WAIT_SECONDS = 30.0
#: After a click, how long the tool waits for the page to report what that button saved.
SETTINGS_WAIT_SECONDS = 10.0
#: How long applying settings waits for the BFS tab to open each page and tab, and to show each change.
TAB_WAIT_SECONDS = 5.0
#: How long applying settings waits for the BFS tab to finish drawing a page it opened (a first
#: metadata read on Load Data takes seconds).
TAB_DRAW_WAIT_SECONDS = 20.0

#: Background-job stage keys for work Claude starts (listed in stage_jobs.JOB_PAGES).
JOB_STAGES: dict[str, str] = {
    "run": "assistant_run",
    "tune": "assistant_tune",
    "preprocess": "assistant_preprocess",
    "autotune": "assistant_autotune",
}

#: Registry ``Stage`` column -> the GUI page that owns those widgets.
PARAM_STAGE_PAGES: dict[str, str] = {
    "io": "load_data",
    "load_data": "load_data",
    "metadata": "load_data",
    "preprocessing": "preprocessing",
    "denoise": "preprocessing",
    "segment": "segmentation",
    "features": "features",
    "classification": "classification",
    "track": "tracking",
    "plugins": "plugins",
    "postprocess": "postprocessing",
    "visualization": "visualization",
    "pipeline": "pipeline",
}


def setting_view(name: str) -> tuple[str | None, tuple[str, str] | None]:
    """The page that owns setting ``name`` and the tab drawing it there (``st.tabs`` key, label), if any.

    The page is the registry's; the tab comes from the pages' source (``setting_tabs``) and is used
    only when it is on that page (``raw`` is drawn on the Pipeline page too, but Load Data owns it).
    """
    row = _REGISTRY.get(name)
    page = PARAM_STAGE_PAGES.get(row["Stage"]) if row else None
    tab = setting_tab(name)
    if tab is not None and (page is None or page == tab.page):
        return tab.page, (tab.tabs_key, tab.label)
    return page, None


SettingView = tuple[str | None, tuple[str, str] | None]


def view_groups(items: list[dict[str, str]]) -> dict[SettingView, list[dict[str, str]]]:
    """``items`` grouped by the page and tab that draw them (``setting_view``), in pipeline order:
    pages in ``Page`` order, tabs in the order the page draws them."""
    order = {page: i for i, page in enumerate(Page.__args__)}  # type: ignore[attr-defined]
    groups: dict[SettingView, list[dict[str, str]]] = {}
    for item in items:
        groups.setdefault(setting_view(item["name"]), []).append(item)

    def rank(view: SettingView) -> tuple[int, int]:
        page, tab = view
        labels = page_tabs().get(tab[0], ("", ()))[1] if tab else ()
        return (order.get(page or "", len(order)), labels.index(tab[1]) if tab and tab[1] in labels else -1)

    return {view: groups[view] for view in sorted(groups, key=rank)}


#: Combinations a segmentation sweep runs without a GPU unless the user confirms more (bfs_tune_grid confirm_cpu).
CPU_SWEEP_MAX_COMBOS = 2


#: Longest a tool call may block waiting for a job; the CLI's MCP timeout is set above it.
MAX_WAIT_SECONDS = 1200

_REGISTRY: dict[str, dict[str, str]] = {row["Parameter"]: row for row in DEFAULT_PARAMS}
_INT_RE = re.compile(r"-?\d+")
_FLOAT_RE = re.compile(r"-?(?:\d+\.\d*|\d*\.\d+)(?:[eE]-?\d+)?")
_URL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}
#: The columns a file-list CSV may name its images in, in the order a run resolves them: the run
#: renames 'File Path' to 'path' when there is no 'path', and `bfs batch` reads the rest in this order.
_PATH_COLUMNS = ("scene_path", "path", "File Path", "file_path", "input_path")
#: How many of the file list's selected rows, and of the other lists beside it, bfs_status shows
#: (the status is sent every turn).
FILE_LIST_ROWS_SHOWN = 10
OTHER_FILE_LISTS_SHOWN = 5


def _file_list_source(params: dict[str, str]) -> str | None:
    """The file-list CSV a 'CSV File of Paths' project reads ("" when none is set); None in any other mode."""
    if params.get("input_mode") != "CSV File of Paths":
        return None
    return params.get("file_list_csv") or params.get("raw") or ""


def _file_list_rows(path: Path, active: Path) -> int | None:
    """The row count of a regular CSV other than ``active`` that names images in a path column; None for
    the active list under any name, a pipe or other non-file, or any other or unreadable CSV.

    Only the header is parsed into a frame and the records counted by streaming, since bfs_status runs
    every turn and the folder may hold large tables that are not file lists."""
    try:
        if not path.is_file() or path.samefile(active):
            return None
        if not any(c in pd.read_csv(path, nrows=0).columns for c in _PATH_COLUMNS):
            return None
        with open(path, encoding="utf-8", errors="replace", newline="") as handle:
            # Skip blank and whitespace-only lines, as pandas does; a line of empty fields is a row.
            return max(sum(1 for r in csv.reader(handle) if len(r) > 1 or "".join(r).strip()) - 1, 0)
    except (OSError, ValueError, csv.Error):
        return None


def _file_name(path: str) -> str:
    """The last component of a local, UNC or Windows path, or of a URL's path: never its authority
    (user:password@host) or its query or fragment (a signature), so "" for a URL with no path. Never
    raises, unlike urlsplit on a malformed host."""
    if _URL_SCHEME.match(url := path.strip()):
        # The authority runs from '://' to the first '/', '?' or '#'; the path from there to '?' or '#'.
        path = re.split(r"[?#]", url, maxsplit=1)[0].split("://", 1)[1].partition("/")[2]
    return path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def file_list_summary(source: str) -> dict[str, Any]:
    """What a file list restricts a run to: its row and selected-row counts, the first selected rows'
    file, scene and timepoint range as written (blank: every scene or timepoint), and the other file
    lists in its folder. A list that cannot be read is reported here, never raised."""
    if not source:
        return {"error": "The project is in file-list mode but file_list_csv is blank."}
    listing = Path(source)
    try:
        if not listing.is_file():
            return {"error": f"{source} is not a local file."}
        frame = pd.read_csv(listing, dtype=str, keep_default_na=False)
    except (OSError, ValueError) as exc:
        return {"error": f"{source} could not be read ({type(exc).__name__}: {exc})."}
    column = next((c for c in _PATH_COLUMNS if c in frame.columns), None)
    if column is None:
        return {"error": f"{source} has no path column (columns: {', '.join(map(str, frame.columns))})."}
    chosen = frame
    if "selected" in frame.columns:
        chosen = frame[frame["selected"].str.strip().str.lower().isin(_TRUE)]
    # `bfs batch` reads a row's scene from 'scene', else from 'scene_index'.
    shown = [
        {
            "file": _file_name(row[column]),
            "scene": next((row[c].strip() for c in ("scene", "scene_index") if row.get(c, "").strip()), ""),
            "tp_start": row.get("tp_start", "").strip(),
            "tp_end": row.get("tp_end", "").strip(),
        }
        for _, row in chosen.head(FILE_LIST_ROWS_SHOWN).iterrows()
    ]
    others = [
        {"name": p.name, "rows": rows}
        for p in sorted(listing.parent.glob("*.csv"))
        if (rows := _file_list_rows(p, listing)) is not None
    ]
    summary: dict[str, Any] = {
        "rows": len(frame),
        "selected": len(chosen),
        "first_selected_rows": shown,
        "other_lists": others[:OTHER_FILE_LISTS_SHOWN],
    }
    if len(others) > OTHER_FILE_LISTS_SHOWN:
        summary["other_lists_total"] = len(others)
    return summary


def _profile_descriptions() -> dict[str, str]:
    """Each named tracking profile (not ``auto``) and its one-line description."""
    from bfs2.tracking.auto_tuner import TRACKING_PROFILES

    return {k: str(v.get("description", "")) for k, v in TRACKING_PROFILES.items() if k != "auto"}


def _profile_choices() -> set[str]:
    """The values track_profile takes: a profile name, auto or none."""
    from bfs2.tracking.profiles import AUTO, NONE

    return {*_profile_descriptions(), AUTO, NONE}


class ParamChange(BaseModel):
    """One parameter change Claude proposes to the user."""

    name: str = Field(description="Exact parameter name from bfs_list_params")
    value: str | int | float | bool = Field(description="New value")
    reason: str = Field(description="One plain sentence for the user: why this value")
    evidence: str = Field(
        description=(
            "Where the value comes from: the tool and field that returned it (e.g. 'bfs_inspect_data: "
            "voxel_size_z_um'), the user's own words, or 'starting point, verify with a trial run'"
        )
    )


def param_kind(default: str) -> str:
    """The type a registry default implies: bool, int, float or str (empty defaults are free text)."""
    if default.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(default):
        return "int"
    if _FLOAT_RE.fullmatch(default):
        return "float"
    return "str"


def listed_options(description: str, default: str) -> list[str]:
    """The choices a description enumerates after its colon (``a | b`` or ``a, b``), if the default is one of them.

    The registry has no enum column; "Nuclei segmentation method: 2d_stitched, 3d_flows" is the
    notation. Requiring the default among the tokens keeps prose lists from reading as choices.
    """
    if ":" not in description:
        return []
    head = re.split(r"\s[(\[]", description.split(":", 1)[1], maxsplit=1)[0]
    tokens = [t.strip() for t in re.split(r"[|,]", head)]
    if len(tokens) < 2 or not all(re.fullmatch(r"[A-Za-z0-9_.+-]+", t) for t in tokens):
        return []
    return tokens if default in tokens else []


#: Suffixes of settings with an empty default that are still numbers (calibration, channel indices).
_POSITIVE_SUFFIXES = ("_um", "_ratio")
_INDEX_SUFFIXES = ("_channel_index", "_count")


def _numbers(text: str) -> list[float] | None:
    """Every comma-separated token as a number (some numeric settings take lists, e.g. '3,5'), or None."""
    try:
        return [float(token) for token in text.split(",")]
    except ValueError:
        return None


def coerce_param_value(name: str, value: str | int | float | bool) -> tuple[str, str | None]:
    """Validate ``value`` for ``name`` against the registry; return its CSV string and an optional note.

    Types are inferred from the registry default, which is only a hint: a setting whose
    default is "0" may be read as a float. So a non-integral value for a whole-number
    default is accepted with a note for Claude to relay, not refused.
    Raises ValueError naming the expected type, so Claude can correct the call.
    """
    row = _REGISTRY.get(name)
    if row is None:
        raise ValueError(
            f"Unknown parameter '{name}'. Look the name up with bfs_list_params; unregistered names are not saved."
        )
    default = row["Value"]
    text = str(value).strip()
    options = listed_options(row["Description"], default)
    if options:
        if text not in options:
            raise ValueError(f"'{name}' takes one of {', '.join(options)}; got {value!r}.")
        return text, None
    kind = param_kind(default)
    if kind == "bool":
        lowered = text.lower()
        if lowered not in _TRUE | _FALSE:
            raise ValueError(f"'{name}' is a true/false setting; got {value!r}.")
        truth = lowered in _TRUE
        return (("True" if truth else "False") if default[:1].isupper() else ("true" if truth else "false")), None
    if kind in ("int", "float"):
        numbers = _numbers(text)
        if numbers is None:
            raise ValueError(f"'{name}' takes a number (default {default}); got {value!r}.")
        if kind == "int" and not all(n.is_integer() for n in numbers):
            return (
                text,
                f"'{name}' defaults to a whole number ({default}); check the value is not rounded where it is read.",
            )
        if kind == "int" and len(numbers) == 1:
            return str(int(numbers[0])), None
        return text, None
    if default == "" and text and name.endswith(_POSITIVE_SUFFIXES):
        numbers = _numbers(text)
        if numbers is None or len(numbers) != 1 or numbers[0] <= 0:
            raise ValueError(f"'{name}' takes a positive number; got {value!r}.")
    if default == "" and text and name.endswith(_INDEX_SUFFIXES):
        numbers = _numbers(text)
        if numbers is None or len(numbers) != 1 or not numbers[0].is_integer() or numbers[0] < 0:
            raise ValueError(f"'{name}' takes a whole number of 0 or more; got {value!r}.")
        return str(int(numbers[0])), None
    return text, None


#: Stages each stage needs run first in a fresh trial folder.
_PREREQUISITES: dict[str, tuple[str, ...]] = {
    "segment": ("preprocess",),
    "features": ("segment",),
    "classify": ("features",),
    "profiling": ("features",),
    "track": ("segment",),
    "plugins": ("segment",),
    "postprocess": ("segment",),
}


def _with_prerequisites(stages: set[str], present: frozenset[str] = frozenset()) -> set[str]:
    """``stages`` plus the stages they need first, except those in ``present`` (outputs already there)."""
    closed = set(stages)
    pending = list(stages)
    while pending:
        for needed in _PREREQUISITES.get(pending.pop(), ()):
            if needed not in closed and needed not in present:
                closed.add(needed)
                pending.append(needed)
    return closed


# ------------------------------------------------------------------ project runs and the app's stage list
#: ``bfs batch`` prints ``Stage: <name> (...)`` as it starts each stage.
_BATCH_STAGE_RE = re.compile(r"^Stage: (\w+)\b")

#: Each run stage's skip-if-exists parameters (``stage_context.SKIP_IF_EXISTS_KEYS``, split by stage).
_SKIP_KEYS: dict[str, tuple[str, ...]] = {
    "preprocess": ("raw_skip_if_exists", "blackref_skip_if_exists", "zatt_skip_if_exists", "denoise_skip_if_exists"),
    "segment": ("seg_skip_if_exists",),
    "features": ("feat_skip_if_exists",),
    "track": ("track_skip_existing",),
}


class BatchStageTracker:
    """Follows ``bfs batch`` output to the stages it has finished.

    A stage is finished when the next one starts, or when the batch exits 0, and only if it printed
    no ``Error`` line (the per-file failure line ``bfs batch`` prints). A stage cut off by a stop or
    a crash is not finished.
    """

    def __init__(self, stages: Sequence[str]) -> None:
        self.stages = list(stages)
        self.current: str | None = None
        self.done: list[str] = []
        self.failed: set[str] = set()

    def feed(self, line: str) -> bool:
        """Read one output line; True when it started the next stage."""
        text = line.strip()
        match = _BATCH_STAGE_RE.match(text)
        if match and match.group(1) in self.stages:
            self._close()
            self.current = match.group(1)
            return True
        if self.current is not None and text.startswith("Error"):
            self.failed.add(self.current)
        return False

    def finish(self, returncode: int) -> None:
        if returncode == 0:
            self._close()
            # A clean exit ran every stage, including one that printed no header.
            self.done = [s for s in self.stages if s in self.done or s not in self.failed]
        self.current = None

    def _close(self) -> None:
        if self.current is not None and self.current not in self.failed and self.current not in self.done:
            self.done.append(self.current)

    def label(self) -> str:
        """``[segment 2/3] `` while a stage runs, for the job's progress line."""
        if self.current is None:
            return ""
        return f"[{self.current} {self.stages.index(self.current) + 1}/{len(self.stages)}] "


def existing_output_notes(output_dir: Path, stages: Sequence[str], *, force: bool, params: dict[str, str]) -> list[str]:
    """One sentence per requested stage whose outputs or checkpoints already exist in ``output_dir``:
    what ``bfs batch`` will skip and what it will overwrite there.

    ``--force`` clears a stage's checkpoints only; the skip-if-exists parameters still keep an
    output that exists, so both are reported.
    """
    from bfs2.ui.streamlit_app.pages.pipeline import _STAGE_STATE_NAMES
    from bfs2.ui.streamlit_app.state import auto_detect_completed_stages
    from bfs2.utils.checkpoint import checkpoint_summary

    detected = set(auto_detect_completed_stages(output_dir))
    checkpoints = checkpoint_summary(output_dir)
    notes: list[str] = []
    for stage in stages:
        has_outputs = _STAGE_STATE_NAMES.get(stage) in detected
        checkpointed = checkpoints.get(stage, 0)
        if not has_outputs and not checkpointed:
            continue
        parts = [f"{stage}: {output_dir} already has {stage} outputs" if has_outputs else f"{stage}: checkpoints exist"]
        if checkpointed:
            parts.append(
                f"force=True clears its {checkpointed} checkpoint(s), so those files run again"
                if force
                else f"{checkpointed} file(s) checkpointed with the same settings are skipped (force=True runs them again)"
            )
        keys_on = _skip_keys_on(stage, params)
        if keys_on:
            parts.append(f"{', '.join(keys_on)} on, so outputs that exist are kept, not recomputed")
        elif stage in _SKIP_KEYS:
            parts.append("files that run overwrite their outputs")
        notes.append("; ".join(parts) + ".")
    return notes


def _skip_keys_on(stage: str, params: dict[str, str]) -> list[str]:
    return [k for k in _SKIP_KEYS.get(stage, ()) if str(params.get(k, "")).strip().lower() in _TRUE]


def stages_that_overwrite(output_dir: Path, stages: Sequence[str], params: dict[str, str]) -> list[str]:
    """The requested stages whose outputs already exist in ``output_dir`` with no skip-if-exists
    setting on: running them replaces those outputs."""
    from bfs2.ui.streamlit_app.pages.pipeline import _STAGE_STATE_NAMES
    from bfs2.ui.streamlit_app.state import auto_detect_completed_stages

    detected = set(auto_detect_completed_stages(output_dir))
    return [s for s in stages if s in _SKIP_KEYS and _STAGE_STATE_NAMES[s] in detected and not _skip_keys_on(s, params)]


def subset_scope_note(output_dir: Path, stages: Sequence[str]) -> str | None:
    """Why a subset does not limit the later stages of a run into an already-preprocessed project.

    ``bfs batch`` cuts ``max_files``/``timepoints``/``scene`` when it preprocesses; segmentation
    then reads every image in the scene's ``preprocessed/`` folder, so a project preprocessed in
    full is segmented (and measured, tracked) in full.
    """
    from bfs2.ui.streamlit_app.state import auto_detect_completed_stages

    later = [s for s in stages if s != "preprocess"]
    if not later or "preprocessing" not in auto_detect_completed_stages(output_dir):
        return None
    return (
        f"subset: max_files, timepoints and scene cut only what preprocessing reads; {', '.join(later)} "
        f"read every image already under {output_dir / 'preprocessed'}, including files and timepoints "
        "outside the subset. To test a few timepoints of a project that is already preprocessed, use "
        "separate_trial=True."
    )


def preprocessing_report(
    steps_enabled: Sequence[str], stages_run: Sequence[str] | None = None, *, succeeded: bool = True
) -> dict[str, Any]:
    """What a preprocessing run was set to do, in words Claude cannot misread.

    Seen live: a run with every step off reported ``channels_processed: []`` and ``stages_run: []``,
    and Claude told the user preprocessing "processed no channels" and was probably the problem.
    ``succeeded`` False (the job or run failed or was stopped) keeps the note from calling a failed
    staging of the raw images expected.
    """
    report: dict[str, Any] = {"steps_enabled": list(steps_enabled)}
    if stages_run is not None:
        report["stages_run"] = list(stages_run)
    if not steps_enabled:
        report["skipped"] = True
        steps = list(PREPROCESSING_STEPS.values())
        off = f"({', '.join(steps[:-1])} and {steps[-1]} are all off)"
        if succeeded:
            report["note"] = (
                f"Preprocessing was skipped: no preprocessing steps are enabled {off}. It only staged the raw "
                "images, unchanged, as TIFFs in preprocessed/Raw, which segmentation reads. That is "
                "expected with these settings, not a failure, and it says nothing about the channels."
            )
        else:
            report["note"] = (
                f"No preprocessing steps are enabled {off}, so preprocessing had only to stage the raw images, "
                "unchanged, as TIFFs in preprocessed/Raw for segmentation. This did not finish: read the error "
                "to see where it stopped. The settings alone are not the failure."
            )
    return report


def _run_notice(*, trial: bool, outcome: str, done: Sequence[str], output_dir: Path, summary: str | None) -> str:
    """The one line the sidebar and Home show for a finished run."""
    finished = ", ".join(done) if done else "no stage"
    head = (
        f"Trial {outcome}: {finished} finished in {output_dir}"
        if trial
        else f"Project run {outcome}: {finished} finished"
    )
    return f"{head}. {summary}" if summary else f"{head}."


def _terminate_tree(proc: subprocess.Popen[str]) -> None:
    """Stop a job's process and everything it started (CP3 denoise, per-device converters)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        proc.terminate()


_CHANNEL_RE = re.compile(r"_C(\d+)_T\d+")
#: Files per (step folder, channel) and Z planes per file read for contrast metrics. The metrics run
#: in the GUI process, and a lattice stack is ~1.75 GB: whole stacks would not fit.
_CONTRAST_FILES = 6
_CONTRAST_PLANES = 16


def contrast_metrics(output_dir: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Per preprocessing step folder and channel: clipping and range use of the uint16 output.

    Measured, not judged: the fraction of voxels at the top of the dtype range (saturated), at 0,
    three percentiles and the share of the range between P1 and P99.9. Reads at most
    ``_CONTRAST_FILES`` stacks per step and channel and ``_CONTRAST_PLANES`` evenly spaced planes
    of each, so memory stays at a few planes whatever the stack size.
    """
    from bfs2.utils.xp import get_array_module

    # CPU statistics on a few planes read by tifffile in the GUI process.
    xp = get_array_module("numpy")
    import tifffile

    root = Path(output_dir) / "preprocessed"
    report: dict[str, dict[str, dict[str, float]]] = {}
    if not root.is_dir():
        return report
    for step in sorted(p for p in root.iterdir() if p.is_dir()):
        by_channel: dict[int, list[Path]] = {}
        for tif_path in sorted(step.rglob("*.tif")):
            match = _CHANNEL_RE.search(tif_path.name)
            if match:
                by_channel.setdefault(int(match.group(1)), []).append(tif_path)
        for channel, files in sorted(by_channel.items()):
            planes: list[Any] = []
            for path in files[:_CONTRAST_FILES]:
                with tifffile.TiffFile(str(path)) as tif:
                    pages = tif.pages
                    picks = sorted(
                        {round(i * (len(pages) - 1) / max(_CONTRAST_PLANES - 1, 1)) for i in range(_CONTRAST_PLANES)}
                    )
                    planes.extend(xp.asarray(pages[i].asarray()).ravel() for i in picks if i < len(pages))
            if not planes:
                continue
            data = xp.concatenate(planes)
            if data.size == 0 or not xp.issubdtype(data.dtype, xp.integer):
                continue
            top = float(xp.iinfo(data.dtype).max)
            p1, p50, p999 = (float(v) for v in xp.percentile(data, [1, 50, 99.9]))
            report.setdefault(step.name, {})[f"C{channel}"] = {
                "saturated_fraction": round(float(xp.mean(data >= top)), 6),
                "zero_fraction": round(float(xp.mean(data == 0)), 6),
                "p1": p1,
                "p50": p50,
                "p99_9": p999,
                "range_used_p1_to_p99_9": round((p999 - p1) / top, 4),
                "files_measured": float(min(len(files), _CONTRAST_FILES)),
                "planes_measured": float(len(planes)),
            }
    return report


def batch_norm_recast(output_dir: Path, roles: dict[str, int]) -> dict[str, str]:
    """The const_ch recast batch-norm would set from this output's denoise float-stats sidecars, or {}."""
    if not roles:
        return {}
    from bfs2.preprocessing.denoise_contrast import compute_optimize_contrast_edits

    return compute_optimize_contrast_edits(Path(output_dir), roles)


def _batch_command() -> list[str]:
    """The ``bfs`` CLI of THIS interpreter: a ``bfs`` on PATH may be another install, or absent.

    Through ``bfs2.cli.main`` like the ``bfs`` script, never ``cli_entry`` directly: ``main`` warms
    up PyTorch's cuBLAS before CuPy loads, without which segmentation dies on Windows + Blackwell.
    """
    return [sys.executable, "-c", "from bfs2.cli import main; main()"]


def json_safe(value: Any, *, depth: int = 4) -> Any:
    """``value`` reduced to what a tool result can carry: JSON types, at most ``depth`` levels deep.

    Page jobs return what their page renders (an auto-tune result object, a list of paths), which
    the MCP response cannot serialize. Objects become their public attributes, then a short repr.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value if not isinstance(value, str) else value[:2000]
    if isinstance(value, Path):
        return str(value)
    if depth <= 0:
        return repr(value)[:200]
    if isinstance(value, dict):
        return {str(k): json_safe(v, depth=depth - 1) for k, v in list(value.items())[:100]}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v, depth=depth - 1) for v in list(value)[:100]]
    if isinstance(value, enum.Enum):
        return json_safe(value.value, depth=depth - 1)
    fields = getattr(value, "__dict__", None)
    if isinstance(fields, dict) and fields:
        return {k: json_safe(v, depth=depth - 1) for k, v in fields.items() if not k.startswith("_")}
    return repr(value)[:200]


def _button_name(page: str, key: str) -> str | None:
    """The BUTTONS name Claude presses widget ``key`` of ``page`` with, or None when it is not pressable."""
    for name, (button_page, registered) in BUTTONS.items():
        if button_page != page:
            continue
        if registered == key or (registered.startswith("re:") and re.match(registered[3:], key)):
            return name
    return None


def _button_key(button: str, registered: str, key: str | None) -> tuple[str, str | None]:
    """The widget key to click: the registered one, or for a button whose key names a channel, file or
    folder (a ``re:`` pattern) the exact ``key`` Claude passes, which must match it. (key, error)."""
    if not registered.startswith("re:"):
        if key is not None and key != registered:
            return registered, f"{button} has the fixed key {registered!r}; leave key out"
        return registered, None
    if key is None:
        return registered, (
            f"{button}'s key names its channel, file or folder ({registered[3:]}): pass the exact key, "
            "from bfs_list_widgets on its page"
        )
    if re.match(registered[3:], key) is None:
        return registered, f"{key!r} is not a key of {button} ({registered[3:]})"
    return key, None


def _widget_value(kind: str, value: Any) -> Any:
    """``value`` as the type a widget of ``kind`` holds: a number box given "3" would fail the page,
    and a checkbox given "yes" would hold the string."""
    if kind in ("checkbox", "toggle"):
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in _TRUE | _FALSE:
            return text in _TRUE
        raise ValueError(f"{value!r} is not true or false")
    if kind in ("number_input", "slider"):
        if isinstance(value, list | tuple):
            return tuple(_widget_value(kind, v) for v in value)
        if isinstance(value, bool) or not isinstance(value, int | float | str):
            raise TypeError(f"{value!r} is not a number")
        number = float(value)
        return int(number) if isinstance(value, int) or (isinstance(value, str) and number.is_integer()) else number
    if kind in ("text_input", "text_area", "color_picker"):
        return str(value)
    if kind == "multiselect":
        return list(value) if isinstance(value, list | tuple) else [value]
    return tuple(value) if kind == "select_slider" and isinstance(value, list) else value


def _settled_pipeline_run(project_root: Path) -> dict[str, Any] | None:
    """The project's Pipeline-page run record, after filing a detached run whose last stage has ended.

    Without this, a run detached during its last stage stayed "in progress" until the Pipeline page
    was drawn in full, and refused every press on another page meanwhile.
    """
    from bfs2.ui.streamlit_app.pages.pipeline import settle_detached_run

    settle_detached_run(project_root)
    return pipeline_run(project_root)


def _detached_stages_waiting(project_root: Path) -> tuple[str, list[str]] | None:
    """(finished stage, stages left) when a detached run's stage completed and only the page can go on.

    A stage that failed or stopped leaves nothing to resume: ``settle_detached_run`` files that run.
    """
    from bfs2.ui.streamlit_app.pages.pipeline import _job_stage_name, pending_run

    pending = pending_run(project_root)
    if pending is None or not pending.remaining():
        return None
    job = get_job(_job_stage_name(pending.in_flight), project_root)
    if job is None or job.status != "completed":
        return None
    return pending.in_flight, pending.remaining()


def press_refusal(button: str, params: dict[str, str], project_root: Path) -> str | None:
    """Why Claude must not press ``button`` now, or None.

    A Pipeline-page run sequences its stages in the BFS tab's script run: pressing anything on
    another page reruns that tab and detaches the run. Publishing runs (network copy, replacing
    published OME-Zarr stores) are the user's own decision.
    """
    page = BUTTONS[button][0] if button in BUTTONS else TOOL_BUTTONS[button].page
    run = _settled_pipeline_run(project_root)
    outcome = None if run is None else run.get("outcome")
    if run is not None and (outcome is None or str(outcome).startswith("detached")):
        stage = run.get("current") or "starting"
        waiting = _detached_stages_waiting(project_root)
        if waiting is not None and button != "stop_pipeline":
            finished, remaining = waiting
            return (
                f"A detached Pipeline-page run is waiting: {finished} finished in the background, and the stages "
                f"left ({', '.join(remaining)}) start only when the Pipeline page is open, once it has checked "
                f"{finished}'s result. Open it with "
                "bfs_focus_page(pipeline) and follow it with bfs_job_status, or press stop_pipeline if the user "
                "does not want those stages."
            )
        if button == "run_pipeline":
            # A second press would start a second sequence beside the one in flight (or the one that resumes).
            return (
                f"A Pipeline-page run is already in progress (stage {stage}). Follow it with bfs_job_status, or "
                "press stop_pipeline first if the user wants to start over."
            )
        if page != "pipeline":
            return (
                f"A Pipeline-page run is in progress (stage {stage}). Pressing a button on the {page} page would "
                "take the tab away from the Pipeline page, which starts its remaining stages (a detached run "
                "resumes only while the Pipeline page is open). Wait for it (bfs_job_status) or press "
                "stop_pipeline first."
            )
    if button == "run_pipeline" and str(params.get("pipeline_run_postprocess", "")).strip().lower() not in _TRUE:
        return None
    reasons = []
    if button in _OVERWRITING_BUTTONS and str(params.get("post_overwrite", "")).strip().lower() in _TRUE:
        reasons.append("post_overwrite is on, so it would replace published OME-Zarr stores")
    if button in _NETWORK_COPY_BUTTONS and str(params.get("post_network_base", "")).strip():
        reasons.append(f"post_network_base is set, so it would copy outputs to {params['post_network_base']}")
    if not reasons:
        return None
    return (
        "Not pressed: "
        + "; ".join(reasons)
        + ". Publishing is the user's decision: explain this and ask them to press it themselves, or turn those "
        "settings off first."
    )


class AssistantTools(DataTools, PlotTools, ViewerTools, BatchTools, GuideTools):
    """Tool methods registered on the MCP server; ``session`` supplies the project and its params CSV.

    The setup, run and memory tools are defined here (``CORE_TOOL_NAMES``); each mixin adds its
    theme's tools and names them in its own ``TOOL_NAMES``.
    """

    CORE_TOOL_NAMES = (
        "bfs_status",
        "bfs_set_project",
        "bfs_inspect_data",
        "bfs_make_file_list",
        "bfs_list_params",
        "bfs_propose_params",
        "bfs_focus_page",
        "bfs_press_button",
        "bfs_list_widgets",
        "bfs_set_widgets",
        "bfs_check_setup",
        "bfs_tune_grid",
        "bfs_optimize_preprocessing",
        "bfs_auto_tune_tracking",
        "bfs_run_pipeline",
        "bfs_job_status",
        "bfs_stop_job",
        "bfs_summarize_outputs",
        "bfs_read_table",
        "bfs_find_recipe",
        "bfs_get_recipe",
        "bfs_apply_recipe",
        "bfs_propose_recipe",
        "bfs_mark_known_bad",
        "bfs_remember",
        "bfs_forget",
    )
    TOOL_NAMES = (
        CORE_TOOL_NAMES
        + DataTools.TOOL_NAMES
        + PlotTools.TOOL_NAMES
        + ViewerTools.TOOL_NAMES
        + BatchTools.TOOL_NAMES
        + GuideTools.TOOL_NAMES
    )

    def __init__(self, session: AssistantSession, *, request_id: Callable[[], str | None] = lambda: None) -> None:
        self.session = session
        self.request_id = request_id
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._procs_lock = threading.Lock()
        #: Load Data's metadata dict per input path, for the parameter rules (header reads only).
        self._metadata_cache: dict[str, dict[str, Any] | None] = {}
        #: The instrument fields of each raw input, for the tracking profile (one header read each).
        self._profile_metadata_cache: dict[str | None, dict[str, str]] = {}
        #: User messages that already ran an unconfirmed CPU sweep, and the last CPU sweep's seconds per case.
        self._cpu_sweep_requests: set[str | None] = set()
        self._cpu_seconds_per_case: float | None = None

    def _app_mode_refusal(self, tool: str, instead: str) -> dict[str, Any] | None:
        """The refusal a background-run tool returns while the user has Claude drive the app."""
        if self.run_mode() != "app":
            return None
        return {
            "ok": False,
            "status": "refused",
            "run_mode": "app",
            "error": (
                f"{tool} runs in the background, and the user chose 'Drive the app' (Runs, next to the model "
                f"picker). {instead} Or ask the user to switch Runs to 'Run in the background'."
            ),
        }

    # ------------------------------------------------------------------ inspect
    @structured_errors
    def bfs_status(self) -> dict[str, Any]:
        """Project overview: input path and mode, the file list's rows (counts; the first selected rows' file, scene, tp_start and tp_end as written, a blank scene or tp meaning all; other lists beside it), channel and calibration settings, which stages have outputs on disk, which stages the Pipeline page runs, pending proposals, the run mode the user chose, the Pipeline page's run and every background job (yours and the pages'). Call this first."""
        from bfs2.ui.streamlit_app.state import auto_detect_completed_stages

        params = self.session.current_params()
        keys = (
            "input_mode",
            "raw",
            "file_list_csv",
            "channel_count",
            "nuclei_channel_index",
            "cyto_channel_index",
            "voxel_xy_um",
            "voxel_z_um",
            "anisotropy_ratio",
            "num_timepoints",
        )
        pipeline = {k.removeprefix("pipeline_run_"): params.get(k, "") for k in params if k.startswith("pipeline_run_")}
        status: dict[str, Any] = {
            "ok": True,
            "project_root": str(self.project_root),
            "project_is_default": self._project_is_default(),
            "params_csv": str(self.session.params_csv),
            "input": {k: params.get(k, "") for k in keys},
            "stages_with_outputs": auto_detect_completed_stages(self.project_root),
            "pipeline_stages_enabled": pipeline,
            "pending_proposals": [
                {"name": p.name, "current": p.current, "value": p.value} for p in self.session.pending_proposals()
            ],
            "auto_apply": self.session.auto_apply,
            "run_mode": self.run_mode(),
            "pipeline_run": self._pipeline_view(),
            "jobs": [self._job_view(job, log_lines=3) for job in jobs_for_project(self.project_root)],
        }
        source = _file_list_source(params)
        if source is not None:
            status["file_list"] = file_list_summary(source)
        if status["project_is_default"]:
            status["note"] = (
                "No project folder is chosen (BFS2's default folder). Once you know the input, set one with "
                "bfs_set_project before running anything; it keeps the settings made so far."
            )
        return status

    @structured_errors
    def bfs_inspect_data(self, path: str | None = None, scene: int | None = None) -> dict[str, Any]:
        """Read an image's metadata: dimensions, voxel sizes (um), channel names, timepoints, scenes, time interval, objective. With no path, reads the project's current input (or the first file of its file list). A directory that is not an OME-Zarr store is listed instead, with the first supported file inspected."""
        from bfs2.io.metadata_extractor import extract_metadata

        target, listing = self._metadata_target(path)
        if listing == []:
            return {
                "ok": True,
                "path": target,
                "is_directory": True,
                "supported_files": [],
                "note": "No supported image files directly in this folder.",
            }
        meta = extract_metadata(target, scene=scene)
        result: dict[str, Any] = {
            "ok": True,
            "path": target,
            "file_type": meta.file_type,
            "dims": meta.dims,
            "shape": list(meta.shape),
            "voxel_size_x_um": meta.voxel_size_x_um,
            "voxel_size_y_um": meta.voxel_size_y_um,
            "voxel_size_z_um": meta.voxel_size_z_um,
            "n_timepoints": meta.n_timepoints,
            "n_channels": meta.n_channels,
            "channel_names": meta.channel_names,
            "n_scenes": meta.n_scenes,
            "scene_names": meta.scene_names[:20],
            "time_interval_ms": meta.time_interval_ms,
            "objective_na": meta.objective_na,
            "objective_mag": meta.objective_mag,
        }
        if meta.voxel_size_x_um and meta.voxel_size_z_um:
            # Computed here, not by the model, so the proposal can cite it.
            result["anisotropy_ratio_z_over_xy"] = round(meta.voxel_size_z_um / meta.voxel_size_x_um, 4)
        if listing is not None:
            result["directory_files"] = listing[:50]
            result["directory_file_count"] = len(listing)
        return result

    @structured_errors
    def bfs_make_file_list(
        self, paths: list[str] | None = None, directory: str | None = None, name: str = "assistant"
    ) -> dict[str, Any]:
        """Write a file-list CSV (one row per image, 'path' column) for multi-file projects, from explicit paths (local, or s3:// / https:// URLs) or every supported image directly inside a directory. Returns the CSV path to propose as file_list_csv with input_mode 'CSV File of Paths'."""
        from bfs2.io.formats import is_supported_image_path

        chosen = list(paths or [])
        if directory:
            folder = Path(directory)
            if not folder.is_dir():
                raise ValueError(f"{directory} is not a directory.")
            chosen += sorted(str(p) for p in folder.iterdir() if is_supported_image_path(str(p)))
        if not chosen:
            raise ValueError("No image paths: pass paths, or a directory that contains supported images.")
        # A URL is checked when BFS2 reads it; only a local path can be checked here.
        missing = [p for p in chosen if not _URL_SCHEME.match(p) and not Path(p).exists()]
        if missing:
            raise ValueError(f"{len(missing)} path(s) do not exist, e.g. {missing[0]}")
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "assistant"
        out = self.project_root / "paths_csv" / f"{safe}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"path": chosen, "selected": [True] * len(chosen)}).to_csv(out, index=False)
        return {"ok": True, "file_list_csv": str(out), "rows": len(chosen), "first": chosen[0]}

    @structured_errors
    def bfs_list_params(
        self, stage: str | None = None, query: str | None = None, names: list[str] | None = None, limit: int = 60
    ) -> dict[str, Any]:
        """Look up processing parameters: name, registry stage, owning GUI page, current value, default, type, description and, for settings BFS2 derives or a stage requires, depends (when it is set automatically, when it is required). Filter by registry stage (io, metadata, preprocessing, denoise, segment, features, classification, track, plugins, postprocess, visualization, pipeline), a text query over names and descriptions, or exact names. Without filters returns the stage list."""
        params = self.session.current_params()
        rows = list(DEFAULT_PARAMS)
        if names:
            wanted = set(names)
            rows = [r for r in rows if r["Parameter"] in wanted]
        if stage:
            rows = [r for r in rows if r["Stage"] == stage]
        if query:
            words = query.lower().split()
            rows = [r for r in rows if all(w in (r["Parameter"] + " " + r["Description"]).lower() for w in words)]
        if not (names or stage or query):
            counts: dict[str, int] = {}
            for r in DEFAULT_PARAMS:
                counts[r["Stage"]] = counts.get(r["Stage"], 0) + 1
            return {"ok": True, "stages": counts, "note": "Pass stage, query or names to list parameters."}
        limit = max(1, min(int(limit), 200))
        return {
            "ok": True,
            "total": len(rows),
            "truncated": len(rows) > limit,
            "params": [
                {
                    "name": r["Parameter"],
                    "stage": r["Stage"],
                    "page": PARAM_STAGE_PAGES.get(r["Stage"], "settings"),
                    "current": params.get(r["Parameter"], r["Value"]),
                    "default": r["Value"],
                    "type": param_kind(r["Value"]) if r["Value"] else "text",
                    "description": r["Description"],
                    **({"depends": PARAM_DEPENDENCIES[r["Parameter"]]} if r["Parameter"] in PARAM_DEPENDENCIES else {}),
                }
                for r in rows[:limit]
            ],
        }

    # ------------------------------------------------------------------ configure
    @structured_errors
    def bfs_propose_params(self, changes: list[ParamChange]) -> dict[str, Any]:
        """Change parameters. With the user's default setting they are saved at once (status "applied") and shown on their page with the reason and an Undo button; if the user switched that off they wait on Home for Apply or Reject. Every change needs a reason and evidence. Checks names, true/false and numeric values and listed choices (types are inferred from the defaults, so notes flag doubtful cases); nothing is proposed if any change is invalid. Propose only what the user's goal needs: BFS2 then sets the settings that follow from them and from the input's metadata (channel count and names, voxel sizes, anisotropy ratio, label-free channel indices) the way the GUI pages do, and lists them under derived with reasons; tell the user about those too. For lattice light-sheet data it also applies the lattice tracking profile once, as the Track page does, and reports it under tracking_profile (the settings it set and the user's own values it kept). To apply any other tracking profile, propose track_profile set to its name (lattice, mouse_organoid, mouse_organoid_mitotic, spinning_disk, slow_moving, fast_moving, dividing, non_dividing, dense, sparse): BFS2 then writes every setting of that profile still at its default, keeps the user's own values, and reports them the same way. track_profile=none turns a profile off and restores the defaults it replaced."""
        if not changes:
            raise ValueError("No changes given.")
        errors: list[str] = []
        prepared: list[dict[str, str]] = []
        notes: list[str] = []
        for change in changes:
            if not change.reason.strip() or not change.evidence.strip():
                errors.append(f"{change.name}: reason and evidence are both required.")
                continue
            try:
                value, note = coerce_param_value(change.name, change.value)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if change.name == "track_profile" and str(value).strip().lower() not in _profile_choices():
                errors.append(
                    f"track_profile: {value!r} is not a tracking profile. Choose one of: "
                    + "; ".join(f"{k} ({d})" for k, d in _profile_descriptions().items())
                    + "; or auto / none."
                )
                continue
            if change.name == "track_profile":
                value = str(value).strip().lower()
            if note:
                notes.append(note)
            prepared.append(
                {
                    "name": change.name,
                    "stage": _REGISTRY[change.name]["Stage"],
                    "value": value,
                    "reason": change.reason.strip(),
                    "evidence": change.evidence.strip(),
                }
            )
        if errors:
            return {"ok": False, "error": "No changes were proposed. Fix these and call again: " + " | ".join(errors)}
        derived, metadata_note = self._derived_changes(prepared)
        merged = {**self.session.current_params(), **{c["name"]: c["value"] for c in prepared + derived}}
        profile, profile_report = self._tracking_profile_changes(merged, {c["name"] for c in prepared})
        if any(i["name"] == "track_profile" for i in profile):
            prepared = [c for c in prepared if c["name"] != "track_profile"]  # auto, resolved to a profile name
        created, kept = self._propose_visibly(prepared + derived + profile)
        applied = self.session.auto_apply
        result: dict[str, Any] = {
            "ok": True,
            "notes": notes,
            "status": "applied" if applied else "awaiting user approval on the Home page",
            "proposals": [{"name": p.name, "current": p.current, "value": p.value} for p in created],
            **kept,
        }
        if derived:
            # Tell the user: these were not asked for, and each says why it follows.
            # The voxel provenance records (``*_from_file``) are bookkeeping, not settings to explain.
            result["derived"] = [
                {"name": d["name"], "value": d["value"], "reason": d["reason"]}
                for d in derived
                if not d["name"].endswith("_from_file")
            ]
        if metadata_note:
            result["metadata_note"] = metadata_note
        if profile_report:
            result["tracking_profile"] = profile_report
        return result

    def _propose_visibly(self, items: list[dict[str, str]]) -> tuple[list[Any], dict[str, Any]]:
        """Propose ``items``, opening each setting's page and tab in the BFS tab first, one tab at a time.

        A setting changed on a tab the page is not showing changes out of the user's sight (a
        label-free setting while Preprocessing shows Black Reference). With auto-apply on, the
        changes are grouped by the page and tab that draw them (``setting_tabs``, read from the pages'
        source) and applied group by group: the tab opens the group's page and tab, then the group is
        applied, and the next group waits until the tab has shown it. With no BFS tab listening the
        groups go through without waiting; with auto-apply off they wait on Home as before. Returns the
        proposals and what :meth:`_keep_applied` reports.
        """
        if not items:
            return [], {}
        if not self.session.auto_apply:
            return self.session.propose(items, request_id=self.request_id()), {}
        groups = view_groups(items)
        created: list[Any] = []
        views = list(groups)
        for index, view in enumerate(views):
            page, tab = view
            if page is not None:
                self.session.request_navigation(page, tab)
                self._wait_for_tab(lambda: not self.session.navigation_waiting())
                # The change lands only once the page is drawn: written while the tab is still drawing it,
                # the page's widgets mount with the old values and their callbacks write those back
                # (seen live: Load Data put the old input back over Claude's).
                self._wait_for_tab(self.session.opened_page_drawn, TAB_DRAW_WAIT_SECONDS)
            created.extend(self.session.propose(groups[view], request_id=self.request_id()))
            if index < len(views) - 1:
                # The tab must finish drawing this group's change before it is sent to the next tab. A
                # poll is not enough: the watcher fragment polls before the rerun that draws the change.
                self._wait_for_tab(
                    functools.partial(self._tab_drew, self.session.params_revision), TAB_DRAW_WAIT_SECONDS
                )
        return created, self._keep_applied(created)

    def _keep_applied(self, created: list[Any]) -> dict[str, Any]:
        """Re-apply, once, any applied setting the open BFS tab wrote back over.

        A page's widget can resend the value it showed before Claude's change when the tab reruns
        (seen live: the Pipeline page's input box put the old input back a second after Claude set
        it, and the tool had already said "applied"). Waits for the tab to draw the last change,
        compares the saved values, and applies the reverted ones again. Returns ``{}`` when every
        change held, else ``reapplied`` and, for any reverted twice, ``not_kept``.
        """
        if not created or not self.session.tab_listening():
            return {}
        self._wait_for_tab(functools.partial(self._tab_drew, self.session.params_revision), TAB_DRAW_WAIT_SECONDS)
        reverted = self._reverted(created)
        if not reverted:
            return {}
        logger.warning("The BFS tab wrote back %s over Claude's change; applying it again", [p.name for p in reverted])
        again = self.session.propose(
            [
                {"name": p.name, "stage": p.stage, "value": p.value, "reason": p.reason, "evidence": p.evidence}
                for p in reverted
            ],
            request_id=self.request_id(),
        )
        self._wait_for_tab(functools.partial(self._tab_drew, self.session.params_revision), TAB_DRAW_WAIT_SECONDS)
        still = [p.name for p in self._reverted(again)]
        report: dict[str, Any] = {"reapplied": [p.name for p in reverted if p.name not in still]}
        if still:
            report["not_kept"] = still
            report["kept_note"] = (
                f"The user's BFS2 tab wrote back the previous value of {', '.join(still)} twice. Tell the user, "
                "and ask them to check the setting on its page."
            )
        return report

    def _reverted(self, proposals: list[Any]) -> list[Any]:
        """The applied proposals whose saved value is no longer the one applied."""
        saved = self.session.current_params()
        return [
            p
            for p in proposals
            if p.status == "applied" and str(saved.get(p.name, "")).strip().lower() != str(p.value).strip().lower()
        ]

    def _tab_drew(self, revision: int) -> bool:
        return self.session.drawn_revision() >= revision

    def _wait_for_tab(self, done: Callable[[], bool], seconds: float | None = None) -> None:
        """Wait (at most ``seconds``, default TAB_WAIT_SECONDS) for a listening BFS tab to reach ``done``;
        no tab, no wait."""
        deadline = time.monotonic() + (TAB_WAIT_SECONDS if seconds is None else seconds)
        while self.session.tab_listening() and not done() and time.monotonic() < deadline:
            time.sleep(0.1)

    @structured_errors
    def bfs_focus_page(self, page: Page) -> dict[str, Any]:
        """Open a page of the BFS2 app for the user (for example the page whose settings you just proposed, or Visualize to review results)."""
        self.session.request_navigation(page)
        return {"ok": True, "page": page}

    def _run_press_stages(self, button: str, params: dict[str, str]) -> list[str] | None:
        """The pipeline stages a Run button starts (the Pipeline page's own rule for run_pipeline), or None."""
        if button == "run_pipeline":
            from bfs2.ui.streamlit_app.pages.pipeline import _compute_enabled_stages, _filter_stages_from_continue

            continue_from = str(params.get("pipeline_continue_from", "") or "beginning")
            return _filter_stages_from_continue(_compute_enabled_stages(params), continue_from)
        stages = RUN_BUTTON_STAGES.get(button)
        return list(stages) if stages is not None else None

    def _run_press_refusal(self, button: str, page: str, confirm_overwrite: bool) -> dict[str, Any] | None:
        """Why a Run button must not be pressed yet: a stage would fail at start, or it would replace
        existing outputs the user has not agreed to replace. None for other buttons, or when it may run."""
        params = self.session.current_params()
        stages = self._run_press_stages(button, params)
        if not stages:
            return None
        gate = self.preflight_gate(stages)
        if gate is not None:
            return {**gate, "button": button, "page": page, "status": "refused", "detail": gate["error"]}
        if confirm_overwrite:
            return None
        effective = params
        if button == "run_pipeline" and str(params.get("pipeline_force_rerun", "")).strip().lower() in _TRUE:
            # Force Rerun All overrides every stage's skip-if-exists for the run.
            effective = {**params, **{k: "False" for keys in _SKIP_KEYS.values() for k in keys}}
        overwrites = stages_that_overwrite(self.project_root, stages, effective)
        if not overwrites:
            return None
        detail = (
            f"Not pressed: this run would replace the project's existing {', '.join(overwrites)} outputs in "
            f"{self.project_root}. Tell the user what would be replaced and ask them; press again with "
            "confirm_overwrite=True only once they agree (or they can turn on the stage's skip-if-exists setting)."
        )
        return {
            "ok": False,
            "button": button,
            "page": page,
            "status": "refused",
            "started": False,
            "would_overwrite": overwrites,
            "existing_outputs": existing_output_notes(self.project_root, stages, force=False, params=effective),
            "detail": detail,
            "error": detail,
        }

    @structured_errors
    def bfs_press_button(
        self, button: Button, scene: int | None = None, confirm_overwrite: bool = False, key: str | None = None
    ) -> dict[str, Any]:
        """Click a button in the user's BFS2 tab, as if they clicked it: the tab opens the button's page (and tab) first, so the user watches the click and its result. Settings the button reads must be saved first with bfs_propose_params; stage runs use the saved settings and show their progress on the page.
        Load Data: load_preview (one scene at the chosen timepoint, Z and channels; scene picks which, 0-based), calculate_crop and calculate_crop_all_scenes (single-file mode), crop_this_file and crop_all_files (file-list mode).
        Pipeline: run_pipeline (Save & Run Pipeline: runs the stages ticked by pipeline_run_*, from pipeline_continue_from, with pipeline_force_rerun / pipeline_dry_run / pipeline_use_gpu / pipeline_continue_on_error; refused while a pipeline run is in progress), stop_pipeline (stops the run: the running stage stops at its next item and no later stage starts), load_pipeline_file_list (loads csv_filepath for 'CSV File of Paths' mode).
        Preprocessing: run_preprocessing / stop_preprocessing (the enabled steps: blackref_enabled, zatt_enabled, denoise_enabled, label_free_enabled); Denoise tab: optimize_contrast (computes the const_ch recast from denoise float-stats and SAVES it itself: const_ch*_raw_max/out_min/out_max and denoise_method, or per-position columns in the file list; these changes get no Undo in the Claude panel, so tell the user first), analyze_preprocessing_inputs and analyze_preprocessing_outputs (intensity histograms), profile_denoise (denoise_profile_* on a sample), generate_alignment_matrix (bead stack -> channel alignment; replaces configs/channel_alignment.json); Label-Free tab: generate_label_free_stats (one timepoint).
        Segmentation: run_segmentation / stop_segmentation (seg_* settings), run_structure_segmentation.
        Features: run_features / stop_features (feat_* settings).
        Classification: compute_feature_curve, train_classifier, evaluate_classifier (cls_* settings, annotated data), predict_cells.
        Tracking: run_tracking / stop_tracking (track_* settings), auto_tune_tracking (estimates from track_masks_folder; read them with bfs_job_status('auto_tuning') and set them with bfs_propose_params), estimate_search_radius, analyze_tracking_refinements.
        Plugins: run_plugins / stop_plugins. Postprocessing: convert_to_omezarr / stop_conversion, generate_manifest, run_all_postprocessing (post_* settings). Visualize: load_visualize_preview.
        The rest of each page's buttons too: the Scan Project buttons; Load Data's file-table buttons (select/deselect all, validate, crop all, save, save & mark complete), scene select/apply, crop histograms, directory scan, TIFF folder parse/apply/reconfigure/reset voxel; the Constant Rescaling Apply and Save buttons (Denoise tab) and the float-output ones; pipeline presets, step presets, Save Parameters, Save Selection, Refresh Status; tracking's auto-tune and refinement Apply; classification's pool, tag, class and settings buttons; Visualize's export, figure and Napari template/class buttons. Text a button reads (a class name, a tag) is a widget: set it first with bfs_set_widgets, or in one call with its then_press. A button whose key names a channel, file or folder (apply_raw_max_p99 is apply_input_p99_ch<channel>) takes that exact key in key, from bfs_list_widgets. Buttons that save settings themselves (an Apply, a preset, a Save) list what they saved on its page with Undo, or leave it waiting on Home while auto-apply is off. Deleting, publishing, resetting progress and opening desktop windows stay the user's.
        Run buttons that start stages (run_pipeline, run_preprocessing, run_segmentation, run_features, run_tracking, run_plugins, run_all_postprocessing) first pass the same checks as bfs_run_pipeline: no project chosen or a stage that would fail at start is refused with ready=false and the fixes (apply them with bfs_check_setup); a run that would replace a stage's existing outputs (no skip-if-exists setting on, or pipeline_force_rerun) is refused with would_overwrite: ask the user, and press again with confirm_overwrite=True only once they agree.
        Returns status pressed (the click ran; the run continues on the page: follow it with bfs_job_status), not_shown (the page did not draw the button; detail says when it does), failed (e.g. no such scene, or the button is disabled), refused (not pressed, detail says why) or no_tab (no BFS2 tab took it)."""
        if button not in BUTTONS:
            return {"ok": False, "error": f"Unknown button {button!r}. Choose one of: {', '.join(BUTTONS)}"}
        if scene is not None and button != "load_preview":
            return {"ok": False, "error": "scene applies to load_preview only"}
        if scene is not None and scene < 0:
            return {"ok": False, "error": "scene is 0-based and cannot be negative"}
        page, widget_key = BUTTONS[button]
        widget_key, key_error = _button_key(button, widget_key, key)
        if key_error is not None:
            return {"ok": False, "error": key_error}
        refusal = press_refusal(button, self.session.current_params(), self.project_root)
        if refusal is not None:
            return {"ok": False, "button": button, "page": page, "status": "refused", "detail": refusal}
        if (run_refusal := self._run_press_refusal(button, page, confirm_overwrite)) is not None:
            return run_refusal
        press_id = self.session.request_press(
            page,
            widget_key,
            scene=scene,
            tab=BUTTON_TABS.get(button),
            hint=BUTTON_SHOWN_WHEN.get(button, ""),
            track_settings=button in SETTINGS_BUTTONS,
        )
        result = self._wait_for_press(press_id, page, "the button", settings=button in SETTINGS_BUTTONS)
        return {"ok": result["status"] == "pressed", "button": button, "page": page, "scene": scene, **result}

    def press_tool_button(self, name: str) -> dict[str, Any]:
        button = TOOL_BUTTONS[name]
        refusal = press_refusal(name, self.session.current_params(), self.project_root)
        if refusal is not None:
            return {"ok": False, "button": name, "page": button.page, "status": "refused", "detail": refusal}
        press_id = self.session.request_press(button.page, button.key, tab=button.tab, hint=button.shown_when)
        result = self._wait_for_press(press_id, button.page, "the button")
        return {"ok": result["status"] == "pressed", "button": name, "page": button.page, **result}

    def _wait_for_press(self, press_id: str, page: str, what: str, *, settings: bool = False) -> dict[str, Any]:
        """Wait for the BFS tab to settle a queued press; settle it here when no tab does in time.

        With ``settings`` (a press whose page may save settings), a click is reported once the page
        said what it saved, or ``SETTINGS_WAIT_SECONDS`` later with a note that it is still saving.
        """
        deadline = time.monotonic() + PRESS_WAIT_SECONDS
        while (result := self.session.press_result(press_id)) is None and time.monotonic() < deadline:
            time.sleep(0.25)
        if result is None and self.session.withdraw_press(press_id):
            result = {
                "status": "no_tab",
                "detail": f"No BFS2 tab picked the request up within {PRESS_WAIT_SECONDS:.0f} s. "
                "Ask the user to open the BFS2 app in a browser tab (not only the Claude window).",
            }
        elif result is None:
            # A tab took it but has not drawn it: settle it so the tab cannot act on it later.
            self.session.finish_press(
                press_id,
                "not_shown",
                f"A BFS2 tab opened the {page} page but did not draw {what} within "
                f"{PRESS_WAIT_SECONDS:.0f} s; it may still be loading the file. Try again once it is shown.",
            )
            result = self.session.press_result(press_id) or {"status": "not_shown", "detail": ""}
        if settings and result["status"] == "pressed":
            deadline = time.monotonic() + SETTINGS_WAIT_SECONDS
            while "settings" not in result and time.monotonic() < deadline:
                time.sleep(0.25)
                result = self.session.press_result(press_id) or result
            if "settings" not in result:
                return {
                    **result,
                    "settings_note": "The page is still working; settings it saves will be listed on its page "
                    "with Undo (or wait on Home while auto-apply is off).",
                }
        return dict(result)

    @structured_errors
    def bfs_list_widgets(self, page: Page) -> dict[str, Any]:
        """The widgets on a page that hold screen state rather than a saved setting: which file-list row Load Data inspects (inspect_sel, a 0-based row index), the preview's scene, timepoint, Z and channel boxes, channel and crop pickers, TIFF layout pickers, and the like. Each has its key, kind, label and, once the user's BFS2 tab has drawn the page, its current value. Set them with bfs_set_widgets. The page's buttons Claude can press are listed too (kind button, press_with: the bfs_press_button name), with the real key of one whose key names a channel, file or folder. Saved settings are not listed: change those with bfs_propose_params."""
        from bfs2.ui.streamlit_app.widget_catalog import find_widget, page_widgets

        catalog = [w for w in page_widgets() if w.page == page]
        drawn = self.session.page_widgets(page)
        widgets: list[dict[str, Any]] = []
        for info in catalog:
            keys = (
                [k for k in (drawn or {}) if find_widget(page, k) == info] if info.key.startswith("re:") else [info.key]
            )
            for key in keys or [info.key]:
                entry: dict[str, Any] = {"key": key, "kind": info.kind, "label": info.label}
                if info.kind == "button":
                    name = _button_name(page, key)
                    if name is None:
                        continue  # the user's to press: deleting, publishing, desktop windows
                    entry["press_with"] = name
                    if drawn is not None:
                        entry["shown"] = key in drawn
                elif drawn is not None and key in drawn:
                    entry["value"] = json_safe(drawn[key])
                elif drawn is not None:
                    entry["shown"] = False
                widgets.append(entry)
        listed = {w["press_with"] for w in widgets if "press_with" in w}
        # Run and Stop are drawn by ui_kit.run_bar, outside the page's own source.
        for name, (button_page, registered) in BUTTONS.items():
            if button_page == page and name not in listed:
                widgets.append({"key": registered, "kind": "button", "label": None, "press_with": name})
        note = (
            "Values are as the user's BFS2 tab last drew this page."
            if drawn is not None
            else "The user's BFS2 tab has not drawn this page yet, so no values are known (open it with bfs_focus_page). "
            "Keys shown as re:... patterns take their real keys from the page once it is drawn."
        )
        return {"ok": True, "page": page, "widgets": widgets, "note": note}

    @structured_errors
    def bfs_set_widgets(
        self,
        page: Page,
        values: dict[str, Any],
        then_press: Button | None = None,
        scene: int | None = None,
        press_key: str | None = None,
    ) -> dict[str, Any]:
        """Set widgets on a page in the user's BFS2 tab as the user would (key -> value, keys from bfs_list_widgets), then optionally press one of that page's buttons with them in place (then_press; scene and press_key as scene and key in bfs_press_button). Example: show file-list row 2 in Load Data's preview with values={"inspect_sel": 2}, then_press="load_preview"; step through rows by calling again with the next row. The tab opens the page, sets each value and runs the widget's own on_change, so anything the page does on a change happens. A value must be one of the widget's options (a selectbox's option, not its label) and within its range.
        Returns status set / pressed, or failed, with widgets: each key's status (set, with shows: what the widget displays when that is not the value itself, such as the file name of an Inspect row; rejected, with the value the page fell back to, after which its previous value is restored; not_shown; disabled). A widget whose change saves settings lists them under settings: applied (each listed on its page with Undo) or needs_approval (auto-apply is off, so they were put back and wait as proposals on Home). Saved settings themselves are changed with bfs_propose_params, not here. Stage Run buttons are pressed with bfs_press_button after the widgets are set."""
        from bfs2.ui.streamlit_app.widget_catalog import find_widget, page_widgets

        if not values:
            return {"ok": False, "error": "values is empty: name at least one widget key and its value"}
        drawn = self.session.page_widgets(page) or {}
        coerced: dict[str, Any] = {}
        for key, value in values.items():
            if key in _REGISTRY:
                return {"ok": False, "error": f"{key} is a saved setting: change it with bfs_propose_params"}
            info = find_widget(page, key)
            if info is not None and info.kind == "button":
                pressable = _button_name(page, key)
                how = f"bfs_press_button({pressable!r})" if pressable else "the user (Claude does not press it)"
                return {"ok": False, "error": f"{key} is a button: it is pressed with {how}, not set"}
            if info is None:
                known = sorted(w.key for w in page_widgets() if w.page == page)
                return {"ok": False, "error": f"No widget {key!r} on the {page} page. Its widgets: {', '.join(known)}"}
            try:
                coerced[key] = _widget_value(info.kind, value)
            except (TypeError, ValueError) as exc:
                return {"ok": False, "error": f"{key} is a {info.kind}: {exc}"}
            if (
                isinstance(drawn.get(key), float)
                and isinstance(coerced[key], int)
                and not isinstance(coerced[key], bool)
            ):
                coerced[key] = float(coerced[key])  # a float number box refuses an int
        button_key: str | None = None
        if then_press is not None:
            if then_press not in BUTTONS:
                return {"ok": False, "error": f"Unknown button {then_press!r}. Choose one of: {', '.join(BUTTONS)}"}
            button_page, button_key = BUTTONS[then_press]
            button_key, key_error = _button_key(then_press, button_key, press_key)
            if key_error is not None:
                return {"ok": False, "error": key_error}
            if button_page != page:
                return {"ok": False, "error": f"{then_press} is on the {button_page} page, not {page}"}
            if self._run_press_stages(then_press, self.session.current_params()) is not None:
                return {
                    "ok": False,
                    "error": f"{then_press} starts a run: set the widgets first, check what they saved, then press "
                    "it with bfs_press_button (which checks the run can start).",
                }
            if (refusal := press_refusal(then_press, self.session.current_params(), self.project_root)) is not None:
                return {"ok": False, "button": then_press, "page": page, "status": "refused", "detail": refusal}
        if scene is not None and then_press != "load_preview":
            return {"ok": False, "error": "scene applies to then_press='load_preview' only"}
        press_id = self.session.request_press(
            page,
            button_key,
            scene=scene,
            tab=BUTTON_TABS.get(then_press) if then_press else None,
            hint=BUTTON_SHOWN_WHEN.get(then_press, "") if then_press else "",
            values=coerced,
        )
        result = self._wait_for_press(press_id, page, "the widgets", settings=True)
        ok = result["status"] == ("pressed" if then_press else "set")
        return {"ok": ok, "page": page, "button": then_press, **json_safe(result)}

    # ------------------------------------------------------------------ check and optimize
    @structured_errors
    def bfs_check_setup(self, stages: list[Stage] | None = None, apply_fixes: bool = True) -> dict[str, Any]:
        """Check the saved parameters before a run, without running anything: every check the chosen stages make when they start (required values, channel indices, Z calibration, label-free models), a simulated stage chain (the folders and channels each stage will write, so a stage reading an input no earlier stage makes is caught), metadata mismatches and red flags in existing outputs. stages defaults to the stages the Pipeline page runs. With apply_fixes (default) the fixes BFS2 can derive (from the data or other settings) are applied through the same path as bfs_propose_params and listed under applied_fixes; what is left needs a choice from you or the user. For lattice light-sheet data the lattice tracking profile is applied with them, once, and reported under tracking_profile. ready=true means the run can start."""
        from bfs2.tuning.analyze import analyze_params

        chosen = list(stages or self._enabled_stages())
        report = self._preflight(chosen)
        applied: list[dict[str, str]] = []
        kept: dict[str, Any] = {}
        fix_items = [
            {
                "name": f.key,
                "stage": _REGISTRY[f.key]["Stage"],
                "value": f.value,
                "reason": f.reason,
                "evidence": "bfs_check_setup: derived by BFS2 (same rule as the GUI)",
            }
            for f in report.fixes()
            if f.key in _REGISTRY
        ]
        # Read against the input the fixes leave behind (a fix can point raw at a TIFF's folder).
        profile, profile_report = self._tracking_profile_changes(
            {**self.session.current_params(), **{i["name"]: i["value"] for i in fix_items}}
        )
        proposed = apply_fixes and bool(fix_items or profile)
        if proposed:
            created, kept = self._propose_visibly(fix_items + profile)
            profile_names = {i["name"] for i in profile}
            applied = [
                {"name": p.name, "value": p.value, "reason": p.reason} for p in created if p.name not in profile_names
            ]
            if self.session.auto_apply:
                report = self._preflight(chosen)
        dataset = self._dataset_csv(name="check", max_files=1)
        findings = analyze_params(
            self.session.params_csv, stages=chosen, dataset_csv=dataset, project_root=self.project_root
        )
        result = {
            "ok": True,
            **report.to_dict(),
            "findings": [
                {"severity": f.severity, "category": f.category, "message": f.message, "fix": f.fix} for f in findings
            ],
        }
        status = "applied" if self.session.auto_apply else "awaiting user approval on the Home page"
        if applied:
            result["applied_fixes"] = applied
        if proposed:
            result.update(kept)
            result["applied_status"] = status
        if profile_report:
            result["tracking_profile"] = {
                **profile_report,
                "status": status if proposed else "not applied: apply_fixes is off",
            }
        return result

    @structured_errors
    def bfs_tune_grid(
        self,
        grid: str,
        metric: str | None = None,
        maximize: bool = True,
        max_files: int = 1,
        timepoints: str | None = "1-1",
        max_combos: int = 12,
        gpu: bool = True,
        wait_seconds: int = 900,
        confirm_cpu: bool = False,
    ) -> dict[str, Any]:
        """Grid-sweep segmentation parameters on a small subset and rank the combinations by an output count (num_objects = mean objects per mask, total_objects, num_masks). grid uses 'name=v1,v2; other=v3,v4'. The subset (max_files, timepoints '1-2', 1-based) is preprocessed once with the saved parameters, then each combination segments it. Runs as a background job in tuning/ (not the project's outputs), in either run mode: tell the user before starting it. Returns the ranking when it finishes within wait_seconds, otherwise poll bfs_job_status('tune'). A count is not a quality score: explain what it does and does not show. Without a GPU (no CUDA, or gpu=False) segmentation is slow: unless confirm_cpu, a sweep runs only its first 2 combinations, at most once per user message, and its result states the measured seconds per case and the estimated time for the rest; ask the user before calling again with confirm_cpu=True."""
        from bfs2.tuning.grid import expand_grid, parse_grid_spec
        from bfs2.tuning.runner import _default_stage_runner, rank_results, results_to_rows, run_grid

        # Its scratch outputs go under the project folder, never BFS2's default one.
        if (refusal := self._no_project_refusal()) is not None:
            return refusal

        max_combos = max(1, min(int(max_combos), 48))
        combos = expand_grid(parse_grid_spec(grid))
        if len(combos) > max_combos:
            raise ValueError(
                f"The grid has {len(combos)} combinations but max_combos is {max_combos} (at most 48); narrow the grid."
            )
        on_cpu = not gpu or not cuda_available()
        grid_size = len(combos)
        if on_cpu and not confirm_cpu:
            if self.request_id() in self._cpu_sweep_requests:
                measured = (
                    f" The last CPU sweep took {self._cpu_seconds_per_case:.0f} s per combination, so these "
                    f"{grid_size} would take about {grid_size * self._cpu_seconds_per_case / 60:.0f} min."
                    if self._cpu_seconds_per_case
                    else ""
                )
                return {
                    "ok": False,
                    "needs_confirmation": True,
                    "cpu": True,
                    "error": "Not started: no GPU, and a CPU sweep already ran for this message." + measured + " "
                    "Ask the user whether to spend that time (then call again with confirm_cpu=True), or stop "
                    "here and report what the sweep showed.",
                }
            self._cpu_sweep_requests.add(self.request_id())
            combos = combos[:CPU_SWEEP_MAX_COMBOS]
        dataset = self._dataset_csv(name="tune", max_files=max_files, timepoints=timepoints)
        scratch = self.project_root / "tuning" / f"assistant_segment_{time.strftime('%Y%m%d_%H%M%S')}"
        subset = scratch / "_subset"
        runner = functools.partial(_default_stage_runner, timeout=3600, command=_batch_command())
        prepare = [
            *_batch_command(),
            "batch",
            str(self.session.params_csv),
            str(dataset),
            "--stages",
            "preprocess",
            "--output-dir",
            str(subset),
            f"--gpu={gpu}",
        ]

        case_seconds: list[float] = []

        def work(job: JobState) -> dict[str, Any]:
            job.update(total=len(combos) + 1, completed=0, current="Preprocessing the subset")
            code = self._run_subprocess(job, prepare, scratch / "preprocess_subset.log", stages=[])
            if job.stop_requested:
                return {"ok": False, "stopped": True, "scratch_dir": str(scratch)}
            if code != 0 or not (subset / "preprocessed").is_dir():
                return {
                    "ok": False,
                    "error": "Preprocessing the subset failed; see the log.",
                    "log": str(scratch / "preprocess_subset.log"),
                }
            job.update(completed=1)

            def counted(
                params_csv: str, dataset_csv: str, stage: str, output_dir: str, use_gpu: bool
            ) -> tuple[bool, str]:
                if job.stop_requested:
                    return False, "stopped by request"
                # A copy, not a link: directory symlinks need extra rights on Windows.
                shutil.copytree(subset / "preprocessed", Path(output_dir) / "preprocessed", dirs_exist_ok=True)
                started = time.monotonic()
                ok, tail = runner(params_csv, dataset_csv, stage, output_dir, use_gpu)
                case_seconds.append(time.monotonic() - started)
                job.update(completed=job.completed + 1, current=f"combination {job.completed}/{len(combos)} done")
                return ok, tail

            results = run_grid(
                base_params_csv=self.session.params_csv,
                dataset_csv=dataset,
                stage="segment",
                combos=combos,
                metric=metric,
                scratch_root=scratch,
                gpu=gpu,
                max_combos=max_combos,
                stage_runner=counted,
            )
            rows = results_to_rows(rank_results(results, maximize=maximize))
            pd.DataFrame(rows).to_csv(scratch / "ranking.csv", index=False)
            report: dict[str, Any] = {
                "ok": any(r.ok for r in results),
                "stopped": job.stop_requested,
                "ranking": rows,
                "scratch_dir": str(scratch),
            }
            if on_cpu and case_seconds:
                per_case = sum(case_seconds) / len(case_seconds)
                self._cpu_seconds_per_case = per_case
                left = grid_size - len(combos)
                report["cpu"] = {
                    "seconds_per_case": round(per_case),
                    "cases_run": len(case_seconds),
                    "cases_left": left,
                    "estimated_minutes_for_the_rest": round(left * per_case / 60),
                }
                if left:
                    report["note"] = (
                        f"No GPU: ran {len(combos)} of {grid_size} combinations ({per_case:.0f} s each, measured). "
                        f"The other {left} would take about {left * per_case / 60:.0f} min; ask the user before "
                        "running them with confirm_cpu=True."
                    )
            return report

        job = self._start("tune", work)
        return self._wait_and_report(job, wait_seconds)

    @structured_errors
    def bfs_optimize_preprocessing(
        self,
        grid: str | None = None,
        max_files: int = 1,
        timepoints: str | None = "1-2",
        max_combos: int = 6,
        gpu: bool = True,
        wait_seconds: int = 900,
    ) -> dict[str, Any]:
        """Measure preprocessing contrast (up to 6 stacks per step and channel, 16 evenly spaced Z planes each) on a small subset, optionally sweeping preprocessing/denoise parameters (grid 'selfcal_black_k=2,3,4; selfcal_headroom=0.2,0.4'). Each combination preprocesses the subset (max_files, timepoints '1-2', 1-based) and reports, per output step and channel: the fraction of pixels saturated at 65535 (clipped bright nuclei), the fraction at 0 (clipped background), P1/P50/P99.9 and the share of the uint16 range between P1 and P99.9. When denoise wrote float-stats sidecars it also returns the batch-norm Constant Rescaling recast (const_ch raw_max/out_min/out_max) this subset implies. Nothing is ranked: explain the trade-off (a higher black point clips dim background and dim nuclei; more headroom avoids saturating bright nuclei but compresses the rest). Runs as a background job in tuning/ (not the project's outputs), in either run mode: tell the user before starting it. Poll bfs_job_status('preprocess')."""
        from bfs2.tuning.grid import expand_grid, parse_grid_spec
        from bfs2.tuning.runner import derive_params_csv

        # Its scratch outputs go under the project folder, never BFS2's default one.
        if (refusal := self._no_project_refusal()) is not None:
            return refusal

        max_combos = max(1, min(int(max_combos), 12))
        combos = expand_grid(parse_grid_spec(grid)) if grid else [{}]
        if len(combos) > max_combos:
            raise ValueError(
                f"The grid has {len(combos)} combinations but max_combos is {max_combos} (at most 12); narrow the grid."
            )
        params = self.session.current_params()
        dataset = self._dataset_csv(name="preprocess", max_files=max_files, timepoints=timepoints)
        scratch = self.project_root / "tuning" / f"assistant_preprocess_{time.strftime('%Y%m%d_%H%M%S')}"
        roles = {
            role: int(params[key])
            for role, key in (("nuclei", "nuclei_channel_index"), ("cyto", "cyto_channel_index"))
            if _INT_RE.fullmatch(params.get(key, "") or "")
        }

        def work(job: JobState) -> dict[str, Any]:
            job.update(total=len(combos), completed=0, current=f"Preprocessing {len(combos)} combination(s)")
            results: list[dict[str, Any]] = []
            for index, overrides in enumerate(combos):
                if job.stop_requested:
                    return {"ok": False, "stopped": True, "combinations": results, "scratch_dir": str(scratch)}
                combo_dir = scratch / f"combo_{index:03d}"
                combo_dir.mkdir(parents=True, exist_ok=True)
                params_csv = derive_params_csv(self.session.params_csv, overrides, combo_dir / "params.csv")
                argv = [
                    *_batch_command(),
                    "batch",
                    str(params_csv),
                    str(dataset),
                    "--stages",
                    "preprocess",
                    "--output-dir",
                    str(combo_dir),
                    f"--gpu={gpu}",
                ]
                job.update(current=f"combination {index + 1}/{len(combos)}: {overrides or 'saved parameters'}")
                code = self._run_subprocess(job, argv, combo_dir / "preprocess.log", stages=[])
                entry: dict[str, Any] = {"combo": index, "overrides": overrides, "ok": code == 0}
                if code == 0:
                    entry["contrast"] = contrast_metrics(combo_dir)
                    recast = batch_norm_recast(combo_dir, roles)
                    if recast:
                        entry["batch_norm_recast"] = recast
                else:
                    entry["log"] = str(combo_dir / "preprocess.log")
                results.append(entry)
                job.update(completed=index + 1)
            return {
                "ok": any(r["ok"] for r in results),
                "stopped": False,
                "denoise_enabled": params.get("denoise_enabled", ""),
                "denoise_method": params.get("denoise_method", ""),
                "combinations": results,
                "scratch_dir": str(scratch),
            }

        job = self._start("preprocess", work)
        return self._wait_and_report(job, wait_seconds)

    @structured_errors
    def bfs_auto_tune_tracking(
        self, mask_dir: str | None = None, profile: str = "auto", run_dynamic: bool = True, wait_seconds: int = 600
    ) -> dict[str, Any]:
        """Estimate tracking parameters from segmentation masks (object sizes, spacing and, with run_dynamic, a first-pass tracking of motion). Returns each estimate with its confidence and rationale, the detected data profile and a quality score. mask_dir defaults to the track_masks_folder parameter, or segmented/ under the project. Background run mode only: when the user has Claude drive the app, press auto_tune_tracking on the Track page instead."""
        from bfs2.tracking.auto_tuner import run_auto_tuning

        refused = self._app_mode_refusal(
            "bfs_auto_tune_tracking",
            "The Track page has its own Auto-Tune: press it with bfs_press_button('auto_tune_tracking') (it reads "
            "track_masks_folder), read "
            "the estimates with bfs_job_status('auto_tuning') and set the ones to keep with bfs_propose_params.",
        )
        if refused is not None:
            return refused
        params = self.session.current_params()
        folder = mask_dir or params.get("track_masks_folder") or "segmented"
        masks = Path(folder) if Path(folder).is_absolute() else self.project_root / folder
        if not masks.is_dir():
            raise ValueError(f"Mask folder {masks} does not exist. Run segmentation first, or pass mask_dir.")
        aniso_text = params.get("anisotropy_ratio", "")
        anisotropy = float(aniso_text) if _FLOAT_RE.fullmatch(aniso_text) or _INT_RE.fullmatch(aniso_text) else None
        voxel_text = params.get("voxel_xy_um", "")
        voxel_xy = float(voxel_text) if _FLOAT_RE.fullmatch(voxel_text) or _INT_RE.fullmatch(voxel_text) else None

        def work(job: JobState) -> dict[str, Any]:
            def progress(current: int, total: int, message: str) -> None:
                job.update(completed=current, total=max(total, 1), current=message)

            result = run_auto_tuning(
                mask_dir=masks,
                profile=profile,
                run_dynamic=run_dynamic,
                anisotropy_ratio=anisotropy,
                progress_callback=progress,
            )
            estimates = []
            for name, est in result.parameters.items():
                if name.startswith("_"):
                    continue
                row: dict[str, Any] = {
                    "name": name,
                    "value": est.value,
                    "confidence": getattr(est.confidence, "value", str(est.confidence)),
                    "rationale": est.rationale,
                    "source": est.source,
                }
                # The Track page stores both units for these two; convert here, as it does.
                if name in ("track_search_radius", "track_max_gap_dist") and voxel_xy:
                    row["companion"] = {f"{name}_um": float(est.value) * voxel_xy}
                estimates.append(row)
            return {
                "ok": True,
                "mask_dir": str(masks),
                "detected_profile": result.detected_profile,
                "quality_score": result.quality_score,
                "processing_time_seconds": result.processing_time_seconds,
                "warnings": result.warnings,
                "estimates": estimates,
            }

        job = self._start("autotune", work)
        return self._wait_and_report(job, wait_seconds)

    # ------------------------------------------------------------------ run
    @structured_errors
    def bfs_run_pipeline(
        self,
        stages: list[Stage],
        max_files: int | None = None,
        timepoints: str | None = None,
        scene: str | None = None,
        trial_name: str | None = None,
        separate_trial: bool = False,
        force: bool = False,
        gpu: bool = True,
        wait_seconds: int = 0,
    ) -> dict[str, Any]:
        """Run pipeline stages headless with the SAVED parameters (proposals the user has not applied are not used), into the PROJECT folder, the same layout a run from the app writes, so the app marks each stage done as it finishes. max_files, timepoints ('1-3', 1-based inclusive) and scene cut the input down to a subset, still written into the project; without them the run uses the input exactly as Load Data saved it (its selected files, timepoint range and scenes). A stage another needs is added when the project has no outputs for it yet (added_stages). existing_outputs says, per stage, what the project already holds and what this run will skip or overwrite there; tell the user. A run that would replace a stage's existing outputs (no skip-if-exists setting on) does not start: it returns started false with would_overwrite, and runs once you pass force=True. A subset only cuts preprocessing: in a project already preprocessed, segmentation and later stages read every preprocessed image (existing_outputs says so). Only for a side-by-side comparison that must leave the project untouched, pass separate_trial=True (or a trial_name): outputs then go to a fresh assistant_trials/<name>/ with every needed stage added, and the app shows it as a finished trial without marking project stages. Every run is logged: its result carries run_id and outcome (ok, failed, qc_fail or stopped) with the QC metrics and any threshold it missed. Runs as a background job shown in the sidebar with its current stage; returns at once (or after wait_seconds). force confirms replacing existing outputs and clears the stages' checkpoints so checkpointed files run again (the skip-if-exists settings still keep outputs that exist). It first runs the same checks as bfs_check_setup and refuses (ready=false, with the fixes) when a stage would fail at start; it also refuses while no project folder is chosen (set one with bfs_set_project). Background run mode only: when the user has Claude drive the app it is refused; run stages with bfs_press_button instead."""
        refused = self._app_mode_refusal(
            "bfs_run_pipeline",
            "Run it on the page with bfs_press_button: save the steps (pipeline_run_*) with bfs_propose_params and "
            "press run_pipeline, or press a stage page's run button (run_segmentation, ...), then follow it with "
            "bfs_job_status.",
        )
        if refused is not None:
            return refused
        unknown = [s for s in stages if s not in PIPELINE_STAGES]
        if not stages or unknown:
            raise ValueError(f"Choose stages from {', '.join(PIPELINE_STAGES)}.")
        if (refusal := self._no_project_refusal()) is not None:
            return refusal
        busy = [job.stage for job in jobs_for_project(self.project_root) if job.is_active]
        if busy:
            raise JobAlreadyRunning(
                f"Background work is still running for this project ({', '.join(busy)}); wait for it or stop it first."
            )
        trial = bool(separate_trial or trial_name)
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", trial_name or "").strip("_") or time.strftime("trial_%Y%m%d_%H%M%S")
        output_dir = self.project_root / "assistant_trials" / name if trial else self.project_root
        if trial and output_dir.exists():
            # Reusing a name must not score outputs a previous trial left behind.
            name = f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
            output_dir = output_dir.with_name(name)
        params = self.session.current_params()
        if trial:
            requested = _with_prerequisites(set(stages))
        else:
            from bfs2.ui.streamlit_app.pages.pipeline import _STAGE_STATE_NAMES
            from bfs2.ui.streamlit_app.state import auto_detect_completed_stages

            detected = set(auto_detect_completed_stages(output_dir))
            present = frozenset(s for s, state in _STAGE_STATE_NAMES.items() if state in detected)
            requested = _with_prerequisites(set(stages), present)
        ordered = [s for s in PIPELINE_STAGES if s in requested]
        refusal = self.preflight_gate(ordered, output_dir=output_dir)
        if refusal is not None:
            return refusal
        existing = [] if trial else existing_output_notes(output_dir, ordered, force=force, params=params)
        if not trial and (max_files or timepoints or scene):
            scope = subset_scope_note(output_dir, ordered)
            if scope:
                existing.append(scope)
        overwrites = [] if trial or force else stages_that_overwrite(output_dir, ordered, params)
        if overwrites:
            # Nothing has started: the user hears what would be replaced before it is.
            return {
                "ok": False,
                "started": False,
                "would_overwrite": overwrites,
                "existing_outputs": existing,
                "error": (
                    f"Not started: this run would replace the project's existing {', '.join(overwrites)} outputs in "
                    f"{output_dir}. Tell the user, then run again with force=True to replace them, or with "
                    "separate_trial=True to leave them untouched."
                ),
            }
        dataset = self._dataset_csv(
            name=f"run_{name}" if trial else "run", max_files=max_files, timepoints=timepoints, scene=scene
        )
        argv = [
            *_batch_command(),
            "batch",
            str(self.session.params_csv),
            str(dataset),
            "--stages",
            ",".join(ordered),
            "--output-dir",
            str(output_dir),
            f"--gpu={gpu}",
        ]
        if force:
            argv.append("--force")
        pending = self.session.pending_proposals()
        log_path = self.session.state_dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"

        def work(job: JobState) -> dict[str, Any]:
            # Published first: the app marks project stages from these as they finish.
            job.set_details(output_dir=str(output_dir), project_run=not trial, stages=ordered, stages_done=[])
            job.update(total=len(ordered), completed=0, current=f"bfs batch --stages {','.join(ordered)}")
            run, params_text = self._begin_run(
                stages=ordered, trial=trial, output_dir=output_dir, dataset=dataset, scene=scene
            )
            files_text = dataset.read_text(encoding="utf-8")
            code = self._run_subprocess(job, argv, log_path, stages=ordered, env_extra={RUN_ID_ENV: run["run_id"]})
            result: dict[str, Any] = {
                "ok": code == 0,
                "returncode": code,
                "stopped": job.stop_requested,
                "trial": trial,
                "output_dir": str(output_dir),
                "log": str(log_path),
            }
            result.update(
                self._finish_run(
                    run,
                    params_text,
                    files_text=files_text,
                    code=code,
                    stopped=job.stop_requested,
                    output_dir=output_dir,
                    log_path=log_path,
                )
            )
            done = list(job.details.get("stages_done", []))
            result["stages_done"] = done
            result["notice"] = _run_notice(
                trial=trial,
                outcome=result["outcome"],
                done=done,
                output_dir=output_dir,
                summary=result.get("summary_line"),
            )
            return result

        job = self._start("run", work)
        report = self._wait_and_report(job, wait_seconds)
        report.update(trial=trial, output_dir=str(output_dir), stages=ordered)
        added = [s for s in ordered if s not in stages]
        if added:
            report["added_stages"] = added
        if existing:
            report["existing_outputs"] = existing
        if pending:
            report["warning"] = (
                f"{len(pending)} proposed change(s) are not applied yet and are NOT used by this run: "
                + ", ".join(p.name for p in pending)
            )
        return report

    @structured_errors
    def bfs_job_status(
        self, job: JobKind | PageJob | None = None, wait_seconds: int = 0, log_lines: int = 30
    ) -> dict[str, Any]:
        """Read-only status of background work in this project: a job you started ('run', 'tune', 'preprocess', 'autotune'), or a stage the pages run, including the ones you started with bfs_press_button ('preprocessing', 'segmentation', 'structure_segmentation' (the Structure Segmentation tab's run), 'features', 'tracking', 'auto_tuning', 'plugins', 'classifier_training', 'classifier_prediction', 'zarr_conversion', 'manifest_generation', 'postprocessing', 'denoise_profile', 'pipeline_classify' / 'pipeline_plugins' / 'pipeline_postprocess' for those Pipeline-page stages, and 'qc_report' for the Visualization page's QC report). With no job: every job plus the Pipeline page's run (its stages, the stage running and how it ended). Each job has status, progress, the current step, elapsed time, the last log lines, and when finished its result or error; a finished preprocessing job (and a run that included preprocess) also has preprocessing: the steps it was set to do, and a note when none was enabled and it was skipped. wait_seconds blocks until it finishes or the time is up."""
        if job is None:
            return {
                "ok": True,
                "pipeline_run": self._pipeline_view(),
                "jobs": [self._job_view(j, log_lines=5) for j in jobs_for_project(self.project_root)],
            }
        if job not in JOB_STAGES and job not in PageJob.__args__:  # type: ignore[attr-defined]
            choices = [*JOB_STAGES, *PageJob.__args__]  # type: ignore[attr-defined]
            return {"ok": False, "error": f"Unknown job {job!r}. Choose one of: {', '.join(choices)}"}
        state = get_job(JOB_STAGES.get(job, job), self.project_root)
        if state is None:
            return {"ok": True, "job": job, "status": "never started"}
        return self._wait_and_report(state, wait_seconds, log_lines=log_lines)

    @structured_errors
    def bfs_stop_job(self, job: JobKind) -> dict[str, Any]:
        """Stop a job Claude started. A pipeline run is terminated with everything it started; a sweep stops before its next combination. The tracking auto-tune cannot be stopped part-way."""
        state = get_job(JOB_STAGES[job], self.project_root)
        if state is None or not state.is_active:
            return {"ok": True, "job": job, "status": "not running"}
        if job == "autotune":
            return {
                "ok": True,
                "job": job,
                "status": "running; the auto-tune cannot be stopped part-way and finishes on its own",
            }
        return {"ok": True, "job": job, "status": self.stop(JOB_STAGES[job])}

    def stop(self, stage: str) -> str:
        """Stop a run or sweep job (also the Home page's Stop button)."""
        state = get_job(stage, self.project_root)
        if state is None or not state.is_active:
            return "not running"
        state.request_stop()
        with self._procs_lock:
            proc = self._procs.get(state.key)
        if proc is not None and proc.poll() is None:
            _terminate_tree(proc)
        return "stop requested"

    @structured_errors
    def bfs_summarize_outputs(self, output_dir: str | None = None) -> dict[str, Any]:
        """Summarize what a run produced in the project (or a trial's output_dir): preprocessed images, segmentation masks with object counts (for up to 40 masks), tracked masks, tracking (per tracking_data.json, up to 10: tracks, frames, tracks spanning all frames, tracks with a parent, i.e. daughters, and dividing tracks), plugins (each manifest's success, error_message and summary, with its tables' row and column counts and value counts of text columns with up to 10 values, e.g. predicted_class gives the population split), feature tables with row and column counts, plus the same red-flag findings bfs_check_setup reports. Read a listed table with bfs_read_table."""
        from bfs2.tuning.analyze import _output_findings
        from bfs2.tuning.metrics import MetricError, score_output

        # A relative output_dir is under the project, as bfs_read_table reads it.
        root = self.project_root / Path(output_dir).expanduser() if output_dir else self.project_root
        if not root.is_dir():
            raise ValueError(f"{root} does not exist.")
        summary: dict[str, Any] = {"ok": True, "output_dir": str(root)}
        pre = root / "preprocessed"
        summary["preprocessed_tifs"] = sum(1 for _ in pre.rglob("*.tif")) if pre.is_dir() else 0
        seg = root / "segmented"
        masks = sorted(seg.rglob("*_cp_masks*.tif")) if seg.is_dir() else []
        summary["masks"] = len(masks)
        tracked = root / "tracked"  # tracking writes *_tracked.tif under tracked/<masks>_tracked/<scene>/
        summary["tracked_masks"] = sum(1 for _ in tracked.rglob("*_tracked.tif")) if tracked.is_dir() else 0
        summary.update(tracking_summary(root))
        summary["plugins"] = plugin_summaries(root)
        if 0 < len(masks) <= 40:
            try:
                summary["segment_metrics"] = score_output("segment", root)[1]
            except MetricError as exc:
                summary["segment_metrics"] = {"error": str(exc)}
        elif masks:
            summary["segment_metrics"] = {
                "note": f"{len(masks)} masks; counts are computed for trials of up to 40 masks."
            }
        try:
            summary["feature_metrics"] = score_output("features", root)[1]
        except MetricError:
            summary["feature_metrics"] = None
        findings = _output_findings(root, ["segment", "features"]) if len(masks) <= 200 else []
        summary["findings"] = [{"severity": f.severity, "message": f.message, "fix": f.fix} for f in findings]
        return summary

    @structured_errors
    def bfs_read_table(
        self, path: str, max_rows: int = 20, columns: tuple[str, ...] = (), output_dir: str | None = None
    ) -> dict[str, Any]:
        """Read-only look at one CSV, TSV or Parquet table in the project, such as a plugin table bfs_summarize_outputs lists or a tracking_statistics.csv: total rows, column names, the first max_rows rows (up to 200; columns picks which), and value counts of text columns with up to 10 values (predicted_class gives the population split). path is absolute, or relative to output_dir as bfs_summarize_outputs lists it (pass the same output_dir; default the project); a path outside the project folder is refused. For merged feature tables use bfs_query_features. Quote numbers as returned."""
        project = self.project_root.resolve()
        base = Path(output_dir).expanduser() if output_dir else project
        base = (base if base.is_absolute() else project / base).resolve()
        table = Path(path).expanduser()
        table = (table if table.is_absolute() else base / table).resolve()
        for target, what in ((base, "output_dir"), (table, "path")):
            if not target.is_relative_to(project):
                raise ValueError(
                    f"{what} {target} is outside the project folder {project}; bfs_read_table reads only tables in it."
                )
        return read_table(table, shown=table.relative_to(project).as_posix(), max_rows=max_rows, columns=columns)

    # ------------------------------------------------------------------ memory
    @structured_errors
    def bfs_find_recipe(self, path: str | None = None, scene: int | None = None) -> dict[str, Any]:
        """Look up recipes saved in earlier sessions for this data. Fingerprints the input from its metadata (channel count and names, voxel size, stack shape, frame interval; no pixels are read) and returns matching recipes best first. Each has a confidence (strong: the same kind of data within tolerance; weak: the same channel count, with each difference listed), its status (candidate or validated), run counts from the run log, any environment change since it last ran, and a shipped recipe's guidance from its author. Also returns settings recorded as known-bad for this kind of data. Call this before optimizing new data."""
        store = MemoryStore()
        fingerprint = self._fingerprint(path, scene)
        matches = store.match(fingerprint)
        result: dict[str, Any] = {
            "ok": True,
            "fingerprint": fingerprint,
            "summary": describe_fingerprint(fingerprint),
            "matches": matches[:5],
            "known_bad": [
                {"params": e.get("params"), "reason": e.get("reason"), "run_id": e.get("run_id"), "at": e.get("at")}
                for e in store.known_bad(fingerprint)[-10:]
            ],
            "memory_dir": str(store.root),
        }
        if not matches:
            result["note"] = (
                "No saved recipe fits this data. Optimize it, then save what works with bfs_propose_recipe."
            )
        return result

    @structured_errors
    def bfs_get_recipe(self, recipe_id: str) -> dict[str, Any]:
        """A saved recipe in full: fingerprint, notes, a shipped recipe's guidance, status, run counts, environment changes since it last ran, and each setting it would change in the current parameters."""
        store = MemoryStore()
        recipe = store.get_recipe(recipe_id)
        stats = store.validation(recipe)
        changes = env_changes(stats.pop("last_ok_env") or {})
        differences = recipe_differences(store.recipe_params(recipe_id), self.session.current_params())
        return {
            "ok": True,
            "recipe": {**recipe, "guidance": shipped_guidance(recipe)},
            "validation": stats,
            "environment_changes": changes,
            "warning": env_warning(changes),
            "changes_to_current": [
                {"name": name, "recipe": value, "current": current}
                for name, (value, current) in list(differences.items())[:80]
            ],
            "n_changes": len(differences),
        }

    @structured_errors
    def bfs_apply_recipe(self, recipe_id: str) -> dict[str, Any]:
        """Set the current parameters to a recipe's processing settings: cropping method, preprocessing, denoise, segmentation, features, classification and tracking. The input, channel roles, calibration, crop box and pipeline toggles stay as they are. The changes go through the same path as bfs_propose_params (listed on their pages with Undo, or awaiting approval). With auto-apply on they are applied group by group in pipeline order, each page and tab opened in the user's BFS2 tab before its settings change, and groups lists them in that order; awaiting approval, they wait on Home together. Later runs record that they used this recipe, and which settings were changed since."""
        store = MemoryStore()
        recipe = store.get_recipe(recipe_id)
        if recipe.get("status") == "retired":
            raise ValueError(f"{recipe_id} is retired; the user retired it in the Claude window.")
        stats = store.validation(recipe)
        changes = env_changes(stats.pop("last_ok_env") or {})
        current = self.session.current_params()
        differences = recipe_differences(store.recipe_params(recipe_id), current)
        reason = f"Recipe {recipe_id} ({recipe.get('status')}; {stats['n_runs_ok']} run(s) ok)."
        evidence = f"recipe {recipe_id}, saved from run {recipe.get('source_run')}"
        items = [
            {"name": name, "stage": _REGISTRY[name]["Stage"], "value": value, "reason": reason, "evidence": evidence}
            for name, (value, _now) in differences.items()
        ]
        groups = view_groups(items)
        # Group by group in pipeline order, each page and tab opened first, as bfs_propose_params does.
        created, kept = self._propose_visibly(items)
        if current.get(RECIPE_PARAM, "") != recipe_id:
            # Recorded with the settings, so every later run (GUI, CLI or Claude) names the recipe.
            # Bookkeeping, not a setting the user needs to watch: no page is opened for it.
            self.session.propose(
                [
                    {
                        "name": RECIPE_PARAM,
                        "stage": _REGISTRY[RECIPE_PARAM]["Stage"],
                        "value": recipe_id,
                        "reason": reason,
                        "evidence": evidence,
                    }
                ],
                request_id=self.request_id(),
            )
        applied = self.session.auto_apply
        return {
            "ok": True,
            "recipe_id": recipe_id,
            "recipe_status": recipe.get("status"),
            "status": "applied" if applied else "awaiting user approval on the Home page",
            "changed": [p.name for p in created],
            **(
                {
                    "groups": [
                        {"page": page, "tab": tab[1] if tab else None, "settings": [i["name"] for i in group]}
                        for (page, tab), group in groups.items()
                    ]
                }
                if applied and items
                else {}
            ),
            **kept,
            "validation": stats,
            "warning": env_warning(changes),
            "note": (
                "A recipe holds processing settings only. Set this data's input (raw or file_list_csv), "
                "channel roles, voxel sizes and frame interval from bfs_inspect_data as usual. Explain the recipe's values only "
                "by its notes and run counts, not with reasons of your own."
            ),
        }

    @structured_errors
    def bfs_propose_recipe(self, run_id: str, name: str, notes: str = "") -> dict[str, Any]:
        """Save the settings a finished run used as a candidate recipe, so later sessions can reuse them for the same kind of data. Refused unless the run's outcome is ok (every stage succeeded and its QC passed). notes: what the settings suit and any caveat, in the user's terms. Only the user can validate a candidate, in the Claude window under Recipes."""
        recipe = MemoryStore().create_recipe(run_id, name, notes)
        return {
            "ok": True,
            "recipe_id": recipe["recipe_id"],
            "status": "candidate",
            "next": "Saved as a candidate. The user can validate it in the Claude window under Recipes.",
        }

    @structured_errors
    def bfs_mark_known_bad(self, run_id: str, params: list[str], reason: str) -> dict[str, Any]:
        """Record settings that made a run fail or give bad results, so later sessions do not retry them on the same kind of data. Name the settings; their values are read from that run's saved parameters."""
        entry = MemoryStore().add_known_bad(run_id, params, reason)
        return {"ok": True, "recorded": entry["params"], "reason": entry["reason"]}

    # ------------------------------------------------------------------ notes
    @structured_errors
    def bfs_remember(self, note: str, scope: NoteScope = "project") -> dict[str, Any]:
        """Save a note that every later message (and session) carries, so the user need not explain it again. One or two self-contained sentences (at most 500 characters) that make sense without this conversation: name the setting, file or step. scope project: facts about this project's data or setup; all_projects: how the user works, in any project. Never store passwords, tokens or signed URLs."""
        saved = add_note(self.project_root, note, scope, by="claude")
        self.session.note_saved(saved.note_id)
        return {"ok": True, "note_id": saved.note_id, "scope": saved.scope, "text": saved.text}

    @structured_errors
    def bfs_forget(self, note_id: str) -> dict[str, Any]:
        """Delete a note that turned out wrong or out of date (its id is listed with the notes in each message)."""
        removed = remove_note(self.project_root, note_id)
        return {"ok": True, "removed": removed.text}

    # ------------------------------------------------------------------ project folder and preflight
    @structured_errors
    def bfs_set_project(
        self,
        project_root: str | None = None,
        data_path: str | None = None,
        reuse_existing: bool = False,
        on_existing: Literal["keep", "merge"] | None = None,
    ) -> dict[str, Any]:
        """Choose the project folder (where settings and every output go), as the sidebar's Project Root does. Only while no project is chosen (bfs_status: project_is_default true; BFS2's default folder with no pipeline outputs); once a project is set only the user changes it, in the sidebar. Call it once you know the input. With no project_root, the folder goes next to the data (data_path, or the project's input) and is named after it: D:/data/exp1.nd2 -> D:/data/exp1_BFS. project_root names the folder yourself (absolute; created if missing). The settings made so far, the conversation and notes move with it, and the user's BFS2 tab opens it. A folder that already has a parameters file is never changed silently: the first call returns needs_choice with that file and the settings you prepared that differ from it. Ask the user whether to keep the folder's settings or merge in the prepared ones, then call again with on_existing='keep' or 'merge' (only the conversation moves in; the folder keeps its own notes). A folder of other files (no parameters file) is refused unless reuse_existing (ask the user first). Tell the user which folder you chose and why."""
        from bfs2.config.params_io import load_params_csv, update_params_in_csv
        from bfs2.ui.streamlit_app.state import save_last_project_root

        from . import move_router

        busy = [job.stage for job in jobs_for_project(self.project_root) if job.is_active]
        if busy:
            raise JobAlreadyRunning(f"Background work is still running ({', '.join(busy)}); wait for it first.")
        params = self.session.current_params()
        if project_root:
            target, why = Path(project_root).expanduser(), "the folder you named"
        else:
            data = data_path or self._first_input()
            if not data:
                raise ValueError("No input yet: pass data_path (the images) or project_root (the project folder).")
            target, why = project_folder_for_data(data), f"next to the input data ({data}), named after it"
        if not target.is_absolute():
            raise ValueError(f"{target} is not an absolute path.")
        old_root = self.project_root
        if target.resolve() == old_root.resolve():
            return {"ok": True, "project_root": str(target), "status": "already the project folder"}
        if not self._project_is_default():
            raise ValueError(
                f"The project folder is already {self.project_root}; only the user changes it, in the sidebar."
            )
        if target.exists() and not target.is_dir():
            raise ValueError(f"{target} is a file, not a folder.")
        assistant_dir = self.session.state_dir.resolve()
        if target.resolve() == assistant_dir or assistant_dir in target.resolve().parents:
            # The move empties that folder afterwards, which would delete the new project with it.
            raise ValueError(f"{target} is inside BFS2's own assistant folder {assistant_dir}; choose another folder.")
        check = check_project_folder(target, params)
        csv = target / PARAMS_RELPATH
        merged: list[str] = []
        differing: list[dict[str, str]] = []
        if check.kind == "new" or (check.kind == "not_a_project" and not csv.is_file()):
            if check.kind == "not_a_project" and not reuse_existing:
                return {
                    "ok": False,
                    "error": f"{check.detail} Nothing was changed. Ask the user whether to use it anyway "
                    "(reuse_existing=true) or choose another folder (project_root=...).",
                }
            carried = self.session.params_csv.is_file()
            csv = create_project(target, self.session.params_csv)
            status = "created" if check.kind == "new" else "opened existing"
            settings = (
                "carried over from the scratch folder"
                if carried
                else "the defaults: nothing had been saved in the scratch folder"
            )
        else:
            differing = prepared_differences(params, load_params_csv(csv))
            if differing and on_existing is None:
                return {
                    "ok": False,
                    "needs_choice": True,
                    "project_root": str(target),
                    "existing_params_csv": str(csv),
                    "folder": check.detail,
                    "differing_settings": differing,
                    "error": f"{target} already has a parameters file ({csv}), and {len(differing)} setting(s) you "
                    "prepared differ from it. Nothing was changed. Ask the user: keep this folder's settings "
                    f"(on_existing='keep'), or merge in the {len(differing)} prepared setting(s) "
                    "(on_existing='merge'); then call bfs_set_project again with their choice.",
                }
            if on_existing == "merge" and differing:
                merged = [d["name"] for d in differing]
            status = "opened existing"
            settings = (
                f"the folder's parameters file with the {len(merged)} prepared setting(s) merged in"
                if merged
                else "the folder's own parameters file is kept; settings prepared in the scratch folder are not in it"
                if differing
                else "the folder's own parameters file is kept; it already matches the settings prepared"
            )
        backups: list[Path] = []

        def relocate() -> None:
            if (backup := self.session.relocate(target, csv)) is not None:
                backups.append(backup)

        # The session's files move before the router is re-keyed: a failed copy leaves both where they were.
        move_router(old_root, target, relocate=relocate)
        # The folder's own file changes only once the move succeeded: a refused or failed move leaves it as it was.
        updates = {d["name"]: d["prepared"] for d in differing if d["name"] in merged} if merged else {}
        file_list_note = None
        if "file_list_csv" in updates:
            # A file list kept in the folder BFS2 started on goes with the settings, as create_project does.
            try:
                listing = carry_file_list(updates["file_list_csv"], old_root, target)
            except OSError as exc:
                # The move is done: finish the merge and say so, rather than stop half way.
                listing = None
                file_list_note = f"The file list {updates['file_list_csv']} could not be copied into {target} ({exc})."
            if listing is not None:
                updates["file_list_csv"] = listing
        if load_params_csv(csv).get("project_root", "") != str(target):
            updates["project_root"] = str(target)
        if updates:
            update_params_in_csv(csv, updates)
        save_last_project_root(str(target))
        self._metadata_cache.clear()
        if backups:
            status += f" (its earlier assistant state is kept in {backups[0]})"
        out: dict[str, Any] = {
            "ok": True,
            "project_root": str(target),
            "status": status,
            "created": check.kind == "new",
            "params_csv": str(csv),
            "settings": settings,
            "why": why,
            "previous": str(old_root),
            "note": "The user's BFS2 tab opens this folder on its next refresh. Tell the user the folder and why.",
        }
        if merged:
            out["merged_settings"] = merged
        if file_list_note:
            out["file_list_note"] = file_list_note
        return out

    def preflight_gate(self, stages: Sequence[str], *, output_dir: Path | None = None) -> dict[str, Any] | None:
        """The refusal to return instead of starting ``stages``, or None when they may start.

        Every path that starts stages for Claude goes through this: bfs_run_pipeline now, and a
        page's Run button pressed for Claude (bfs_press_button) when it starts a stage.
        """
        if (refusal := self._no_project_refusal()) is not None:
            return refusal
        report = self._preflight(stages, output_dir=output_dir)
        if report.ok:
            return None
        return {
            "ok": False,
            **report.to_dict(),
            "error": "Not started: a stage would fail at start. Apply the fixes with bfs_check_setup "
            "(it applies those BFS2 can derive) and settle the rest, then run again.",
        }

    def _no_project_refusal(self) -> dict[str, Any] | None:
        """The refusal for any tool that writes outputs while no project folder is chosen, else None."""
        if not self._project_is_default():
            return None
        return {
            "ok": False,
            "ready": False,
            "error": "No project folder is chosen yet (this is BFS2's default folder). Call bfs_set_project "
            "first, so the outputs go to a folder for this data.",
        }

    def _preflight(self, stages: Sequence[str], *, output_dir: Path | None = None) -> PreflightReport:
        params = self.session.current_params()
        metadata, _note = self._input_metadata(params)
        root = output_dir if output_dir is not None else self.project_root
        return preflight(params, stages, project_root=root, metadata=metadata)

    def _enabled_stages(self) -> list[str]:
        params = self.session.current_params()
        enabled = [s for s in PIPELINE_STAGES if params.get(f"pipeline_run_{s}", "").lower() in _TRUE]
        return enabled or ["preprocess", "segment"]

    def _input_metadata(self, params: dict[str, str]) -> tuple[dict[str, Any] | None, str | None]:
        """Load Data's metadata dict for the input ``params`` name, or (None, why not)."""
        from bfs2.io.metadata_extractor import extract_metadata

        try:
            target, listing = self._metadata_target(None, params)
        except ValueError:
            return None, None
        if listing == []:
            return None, f"No supported image files in {target}."
        if target not in self._metadata_cache:
            try:
                self._metadata_cache[target] = ui_metadata(extract_metadata(target))
            except Exception as exc:  # noqa: BLE001 - the rules that need the file are skipped, and said so
                logger.info("Could not read metadata of %s for the parameter rules: %s", target, exc)
                self._metadata_cache[target] = None
        meta = self._metadata_cache[target]
        return meta, None if meta else f"Could not read the metadata of {target}; channel and voxel rules skipped."

    def _derived_changes(self, prepared: list[dict[str, str]]) -> tuple[list[dict[str, str]], str | None]:
        """The settings the GUI would derive from ``prepared`` and the input, as proposals (explicit ones win)."""
        explicit = {c["name"] for c in prepared}
        merged = {**self.session.current_params(), **{c["name"]: c["value"] for c in prepared}}
        metadata, note = self._input_metadata(merged)
        return [
            {
                "name": d.key,
                "stage": _REGISTRY[d.key]["Stage"],
                "value": d.value,
                "reason": d.reason,
                "evidence": "derived by BFS2 (same rule as the GUI)",
            }
            for d in resolve_dependent_params(merged, metadata)
            if d.key not in explicit and d.key in _REGISTRY
        ], note

    def _tracking_profile_changes(
        self,
        params: dict[str, str],
        explicit: Collection[str] = (),
    ) -> tuple[list[dict[str, str]], dict[str, Any] | None]:
        """The tracking profile changes a proposal implies, as proposals, and what to tell Claude.

        ``track_profile`` proposed by name applies that profile; ``none`` turns the previous one off; ``auto``
        turns it off and lets the instrument decide again. Otherwise this is the decision the Track page and
        ``bfs batch`` make (:func:`tracking_profile_setup`): only while ``track_profile`` is auto, and only
        settings still at their registry default, so a value the user set is kept and reported, never
        overwritten. ``explicit`` names settings this call already sets, which win. Returns no report when no
        profile applies.
        """
        from bfs2.tracking.profiles import AUTO, NONE

        chosen = str(params.get("track_profile") or AUTO).strip().lower()
        if "track_profile" not in explicit:
            pending = {p.name: str(p.value) for p in self.session.pending_proposals()}
            if str(pending.get("track_profile", AUTO)).strip().lower() != AUTO:
                # a profile waiting on Home is the user's choice: detection only runs while the profile is auto
                return [], None
            # Detect over the values still waiting on Home too (auto-apply off): a queued user value counts as set,
            # so it is kept and reported, not replaced by the profile's (a new proposal supersedes the queued one).
            # What this call sets or derives wins over both.
            saved = self.session.current_params()
            changed = {k: v for k, v in params.items() if k in explicit or str(v) != str(saved.get(k, v))}
            return self._detected_profile_changes({**params, **pending, **changed}, explicit)
        # Build on what the parameters will be once everything still waiting on Home is approved (auto-apply
        # off), not on the CSV alone: a profile proposed earlier and not yet approved is the one being replaced.
        before = self._effective_params()
        previous = str(before.get("track_profile") or AUTO).strip().lower()
        eff = {**before, **{k: params[k] for k in explicit if k in params}}
        if chosen not in (AUTO, NONE):
            return self._named_profile_changes(chosen, previous, eff, explicit)
        off_items, off_report = self._profile_off_changes(previous, eff, explicit)
        if chosen == NONE:
            return off_items, off_report
        # auto: the previous profile is off first, then the instrument decides as for a new project
        det_items, det_report = self._detected_profile_changes(
            {**eff, **{i["name"]: str(i["value"]) for i in off_items}}, explicit
        )
        if det_report is None:
            return off_items, off_report
        # auto resolves once and then records the profile it applied, as the run set-up does: the explicit auto
        # becomes the detected name, so a later track_profile=none knows what to turn off
        det_items.append(
            {
                "name": "track_profile",
                "stage": _REGISTRY["track_profile"]["Stage"],
                "value": det_report["profile"],
                "reason": f"auto resolved to the '{det_report['profile']}' profile ({det_report['reason']}); the project "
                "now records it, as a run's set-up does.",
                "evidence": "derived by BFS2 from the input's instrument metadata (same rule as the Track page)",
            }
        )
        det_report["recorded_as"] = det_report["profile"]
        names = {i["name"] for i in det_items}
        if off_report:
            det_report["replaced"] = off_report["replaced"]
        return [i for i in off_items if i["name"] not in names] + det_items, det_report

    def _effective_params(self) -> dict[str, str]:
        """The saved parameters with the proposals still waiting on Home over them, in the order made."""
        params = dict(self.session.current_params())
        for p in self.session.pending_proposals():
            params[p.name] = str(p.value)
        return params

    def _detected_profile_changes(
        self, params: dict[str, str], explicit: Collection[str]
    ) -> tuple[list[dict[str, str]], dict[str, Any] | None]:
        """The profile the input's instrument calls for (lattice light-sheet data), while track_profile is auto."""
        from bfs2.tracking.profiles import raw_input_for_profile, read_profile_metadata, tracking_profile_setup

        raw = raw_input_for_profile(params)
        if raw not in self._profile_metadata_cache:
            self._profile_metadata_cache[raw] = read_profile_metadata(raw)
        setup = tracking_profile_setup(self._profile_metadata_cache[raw], params)
        if not setup.profile or not setup.updates:
            return [], None
        reason = (
            f"Lattice light-sheet data ({setup.reason}): the '{setup.profile}' tracking profile (the Figure 5 "
            "settings), applied once while track_profile is auto, as the Track page does. Settings already "
            "changed from their defaults are kept."
        )
        items = [
            {
                "name": key,
                "stage": _REGISTRY[key]["Stage"],
                "value": coerce_param_value(key, value)[0],
                "reason": reason,
                "evidence": "derived by BFS2 from the input's instrument metadata (same rule as the Track page)",
            }
            for key, value in setup.updates.items()
            if key in _REGISTRY and key not in explicit
        ]
        report = {
            "profile": setup.profile,
            "reason": setup.reason,
            "settings": [i["name"] for i in items if i["name"] != "track_profile"],
            "kept": {k: str(v) for k, v in setup.kept.items()},
            "note": "Tell the user the tracking profile was applied for their lattice light-sheet data, which "
            "settings it set, and which of their own values it kept. It turns off with track_profile=none "
            "(the Track page's 'Use the lattice tracking profile' box). The bead filter (track_bead_filter) is "
            "not part of it: ask the user whether the dataset has fiducial beads.",
        }
        return items, report

    def _named_profile_changes(
        self, profile: str, previous: str, params: dict[str, str], explicit: Collection[str]
    ) -> tuple[list[dict[str, str]], dict[str, Any] | None]:
        """A tracking profile Claude chose by name, as proposals: every setting of it still at its registry
        default (the Track page preset's rule), the user's own values kept and reported. Writing only the name
        would mark the profile applied without changing a setting, since a project naming a profile is never
        resolved again.

        Switching from another named profile (``previous``) first turns that one off (every setting still at
        its value goes back to the default), so its values are neither kept as if the user had chosen them nor
        left behind where the new profile names nothing."""
        from bfs2.tracking.profiles import apply_profile, profile_reverts, same_setting

        reverts: dict[str, Any] = {}
        if previous != profile and previous in _profile_descriptions():
            reverts = {k: v for k, v in profile_reverts(previous, params).items() if k != "track_profile"}
        base = {**params, **{k: str(v) for k, v in reverts.items()}}
        setup = apply_profile(profile, base)
        description = _profile_descriptions().get(profile, "")
        reason = (
            f"The '{profile}' tracking profile ({description}), applied as the Track page's preset is: every "
            "setting it names that is still at its default. Settings already changed from their defaults are kept."
        )
        off_reason = f"Switching from the '{previous}' tracking profile: its setting goes back to the default."
        rows: dict[str, tuple[Any, str, str]] = {
            k: (v, off_reason, "the registry default of each setting") for k, v in reverts.items()
        }
        for key, value in setup.updates.items():
            rows[key] = (
                value,
                reason,
                f"BFS2 tracking profile '{profile}' (bfs2.tracking.auto_tuner.TRACKING_PROFILES)",
            )
        items = [
            {
                "name": key,
                "stage": _REGISTRY[key]["Stage"],
                "value": coerce_param_value(key, value)[0],
                "reason": why,
                "evidence": evidence,
            }
            for key, (value, why, evidence) in rows.items()
            if key in _REGISTRY and key not in explicit and not same_setting(params.get(key), value)
        ]
        report = {
            "profile": profile,
            "reason": f"chosen by name: {description}",
            "settings": [i["name"] for i in items],
            "kept": {k: str(v) for k, v in setup.kept.items()},
            "note": f"Tell the user the '{profile}' tracking profile was applied, which settings it set and which of "
            "their own values it kept. It turns off with track_profile=none, which restores the defaults it replaced.",
        }
        if reverts:
            report["replaced"] = previous
        return items, report

    def _profile_off_changes(
        self, previous: str, params: dict[str, str], explicit: Collection[str]
    ) -> tuple[list[dict[str, str]], dict[str, Any] | None]:
        """Turning the named profile ``previous`` off: every setting still at its value goes back to the registry
        default (what turning the profile off on the Track page does); a value the user changed since is kept
        and reported."""
        from bfs2.tracking.profiles import profile_kept, profile_reverts

        if previous not in _profile_descriptions():
            return [], None
        reverts = {k: v for k, v in profile_reverts(previous, params).items() if k != "track_profile"}
        reason = f"Turning the '{previous}' tracking profile off restores the defaults it replaced."
        items = [
            {
                "name": key,
                "stage": _REGISTRY[key]["Stage"],
                "value": coerce_param_value(key, value)[0],
                "reason": reason,
                "evidence": "the registry default of each setting",
            }
            for key, value in reverts.items()
            if key in _REGISTRY and key not in explicit
        ]
        kept = {k: str(v) for k, v in profile_kept(previous, params).items() if k not in explicit}
        report = {
            "profile": str(params.get("track_profile") or ""),
            "replaced": previous,
            "reason": f"the '{previous}' profile was turned off",
            "settings": [i["name"] for i in items],
            "kept": kept,
            "note": f"Tell the user the '{previous}' tracking profile was turned off, which settings went back to "
            "their defaults, and which of their own values (changed after the profile was applied) were kept.",
        }
        return items, report

    # ------------------------------------------------------------------ helpers
    def _project_is_default(self) -> bool:
        """True while no project folder is chosen (see :func:`project_unchosen`)."""
        return project_unchosen(self.project_root)

    def _metadata_target(self, path: str | None, params: dict[str, str] | None = None) -> tuple[str, list[str] | None]:
        """What to read metadata from, and the supported files when ``path`` is a folder of them
        (an empty list when it holds none). A TIFF folder is read as one dataset. Without
        ``path``, the input ``params`` (default: the saved ones) name."""
        from bfs2.io.formats import is_supported_image_path
        from bfs2.io.metadata_extractor import is_zarr_directory

        target = path or self._first_input(params)
        if not target:
            raise ValueError("No path given and the project has no input yet. Ask the user where the images are.")
        candidate = Path(target)
        if not candidate.is_dir() or is_zarr_directory(str(candidate)):
            return target, None
        files = sorted(str(p) for p in candidate.iterdir() if p.is_file() and is_supported_image_path(str(p)))
        if files and not all(f.lower().endswith((".tif", ".tiff")) for f in files):
            return files[0], files
        return target, files

    def _fingerprint(self, path: str | None = None, scene: int | None = None) -> dict[str, Any]:
        from bfs2.io.metadata_extractor import extract_metadata

        target, listing = self._metadata_target(path)
        if listing == []:
            raise ValueError(f"No supported image files in {target}.")
        return fingerprint_from_metadata(extract_metadata(target, scene=scene))

    def _begin_run(
        self, *, stages: list[str], trial: bool, output_dir: Path, dataset: Path, scene: str | None
    ) -> tuple[dict[str, Any], str]:
        """The run log's opening half, read before the run starts: parameters, inputs, environment, recipe."""
        csv = self.session.params_csv
        params_text = csv.read_text(encoding="utf-8") if csv.exists() else ""
        params = self.session.current_params()
        frame = pd.read_csv(dataset, dtype=str, keep_default_na=False)
        column = next((c for c in ("scene_path", "path", "file_path", "input_path") if c in frame.columns), None)
        inputs = list(frame[column]) if column else []
        run: dict[str, Any] = {
            "run_id": MemoryStore.new_run_id(),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "host": socket.gethostname(),
            "request_id": self.request_id(),
            "project_root": str(self.project_root),
            "output_dir": str(output_dir),
            "trial": trial,
            "stages": list(stages),
            "dataset": {
                "inputs": inputs[:20],
                "n_inputs": len(inputs),
                **{c: frame[c].iloc[0] for c in ("tp_start", "tp_end", "scene") if c in frame.columns and len(frame)},
            },
            "params_sha256": params_digest(params_text),
            "env": current_env(params),
            "recipe": self._recipe_use(params),
        }
        if "preprocess" in stages:
            run["preprocessing_steps"] = preprocessing_steps_enabled(params)
        try:
            run["fingerprint"] = self._fingerprint(scene=int(scene) if scene and str(scene).isdigit() else None)
        except Exception as exc:  # noqa: BLE001 - the run goes ahead; the log says why it has no fingerprint
            run["fingerprint"] = None
            run["fingerprint_error"] = f"{type(exc).__name__}: {exc}"
        return run, params_text

    def _recipe_use(self, params: dict[str, str]) -> dict[str, Any] | None:
        recipe_id = (params.get(RECIPE_PARAM) or "").strip()
        if not recipe_id:
            return None
        try:
            recipe_params = MemoryStore().recipe_params(recipe_id)
        except (OSError, ValueError):
            return {"recipe_id": recipe_id, "recipe_found": False}
        return {"recipe_id": recipe_id, "modified_params": sorted(recipe_differences(recipe_params, params))}

    def _finish_run(
        self,
        run: dict[str, Any],
        params_text: str,
        *,
        files_text: str | None = None,
        code: int,
        stopped: bool,
        output_dir: Path,
        log_path: Path,
    ) -> dict[str, Any]:
        """Close the run log: outcome, errors, QC; written whatever the outcome."""
        store = MemoryStore()
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines() if log_path.exists() else []
        run.update(
            finished_at=datetime.now().isoformat(timespec="seconds"),
            returncode=code,
            log=str(log_path),
            summary_line=next((line.strip() for line in reversed(lines) if "Batch Complete" in line), None),
            errors=[line.strip() for line in lines if line.strip().startswith("Error")][:5],
        )
        if stopped:
            run["outcome"] = "stopped"
        elif code != 0:
            run["outcome"] = "failed"
        else:
            try:
                metrics = measure_qc(output_dir, run["stages"])
            except Exception as exc:  # noqa: BLE001 - an unmeasurable output fails the thresholds below
                metrics = {}
                run["qc_error"] = f"{type(exc).__name__}: {exc}"
            run["qc"] = {"metrics": metrics}
            run["qc_failures"] = qc_failures(metrics, run["stages"], store.config()["qc"])
            run["outcome"] = "qc_fail" if run["qc_failures"] else "ok"
        report: dict[str, Any] = {"run_id": run["run_id"], "outcome": run["outcome"]}
        if run.get("summary_line"):
            report["summary_line"] = run["summary_line"]
        if run.get("qc"):
            report["qc_metrics"] = run["qc"]["metrics"]
        if run.get("qc_failures"):
            report["qc_failures"] = run["qc_failures"]
        if run.get("recipe"):
            report["recipe"] = run["recipe"]
        if "preprocessing_steps" in run:
            # qc_fail ran every stage to the end; only the output fell short of the thresholds.
            report["preprocessing"] = preprocessing_report(
                run["preprocessing_steps"], succeeded=run["outcome"] in ("ok", "qc_fail")
            )
        try:
            store.record_run(run, params_text, files_text)
        except OSError as exc:
            logger.warning("Could not log run %s in %s: %s", run["run_id"], store.root, exc)
            report["memory_error"] = f"The run was not logged ({exc}); it cannot become a recipe."
        return report

    def _first_input(self, params: dict[str, str] | None = None) -> str | None:
        params = params if params is not None else self.session.current_params()
        source = _file_list_source(params)
        if source is not None:
            if source and Path(source).is_file():
                frame = pd.read_csv(source, dtype=str, keep_default_na=False)
                for column in _PATH_COLUMNS:
                    if column in frame.columns and len(frame):
                        return str(frame.iloc[0][column])
            return None
        return params.get("raw") or None

    def _dataset_csv(
        self, *, name: str, max_files: int | None = None, timepoints: str | None = None, scene: str | None = None
    ) -> Path:
        """Materialize the project's input as the dataset CSV ``bfs batch`` reads, optionally cut down to a trial subset."""
        params = self.session.current_params()
        source = _file_list_source(params)
        if source is not None:
            if not source or not Path(source).is_file():
                raise ValueError("The project is in file-list mode but file_list_csv does not point at a CSV.")
            frame = pd.read_csv(source, dtype=str, keep_default_na=False)
            if "File Path" in frame.columns and "path" not in frame.columns:
                frame = frame.rename(columns={"File Path": "path"})
            if "selected" in frame.columns:
                frame = frame[frame["selected"].str.strip().str.lower().isin(_TRUE)]
        else:
            raw = params.get("raw", "")
            if not raw:
                raise ValueError(
                    "The project has no input (raw is empty). Propose raw first and have the user apply it."
                )
            frame = pd.DataFrame({"path": [raw]})
        if frame.empty:
            raise ValueError("The input has no selected files.")
        if max_files:
            frame = frame.head(max(1, int(max_files)))
        if timepoints:
            match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", timepoints)
            if match is None:
                raise ValueError(f"timepoints must look like '1-3' or '2' (1-based, inclusive); got {timepoints!r}.")
            start = int(match.group(1))
            frame = frame.assign(tp_start=str(start), tp_end=str(int(match.group(2) or start)))
        if scene is not None:
            frame = frame.assign(scene=str(scene))
        out = self.session.state_dir / f"dataset_{name}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False)
        return out

    def _start(self, kind: str, work: Callable[[JobState], dict[str, Any]]) -> JobState:
        if kind != "run":
            return start_job(JOB_STAGES[kind], self.project_root, work)
        # Page-side hooks, run on a script thread once the run has finished (never here).
        from bfs2.ui.streamlit_app.assistant_sync import complete_assistant_run, render_assistant_run_summary

        return start_job(
            JOB_STAGES[kind],
            self.project_root,
            work,
            on_complete=complete_assistant_run,
            render_summary=render_assistant_run_summary,
        )

    def _run_subprocess(
        self,
        job: JobState,
        argv: list[str],
        log_path: Path,
        *,
        stages: Sequence[str],
        env_extra: dict[str, str] | None = None,
    ) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **(env_extra or {})}
        if job.stop_requested:
            return -1
        tracker = BatchStageTracker(stages) if stages else None
        with open(log_path, "w", encoding="utf-8") as log:
            log.write(" ".join(argv) + "\n")
            proc = subprocess.Popen(
                argv,
                # Its own process group, so a stop reaches the processes bfs batch starts in turn.
                start_new_session=os.name != "nt",
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=self.project_root,
                env=env,
            )
            with self._procs_lock:
                self._procs[job.key] = proc
            # stop() sets the flag before it looks the process up, so a stop that found nothing
            # registered yet is seen here.
            if job.stop_requested:
                _terminate_tree(proc)
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    log.write(line)
                    text = line.rstrip()
                    if not text:
                        continue
                    if tracker is not None and tracker.feed(text):
                        job.update(completed=len(tracker.done))
                        job.set_details(stage=tracker.current, stages_done=list(tracker.done))
                    job.update(current=((tracker.label() if tracker else "") + text)[:200])
                    job.log("error" if "error" in text.lower() else "info", text[:300])
                code = proc.wait()
            finally:
                with self._procs_lock:
                    self._procs.pop(job.key, None)
        if tracker is not None:
            tracker.finish(code)
            job.set_details(stage=None, stages_done=list(tracker.done))
        if code == 0:
            job.update(completed=len(stages))
        return code

    def _wait_and_report(self, job: JobState, wait_seconds: int, *, log_lines: int = 15) -> dict[str, Any]:
        deadline = time.monotonic() + max(0, min(int(wait_seconds), MAX_WAIT_SECONDS))
        while job.is_active and time.monotonic() < deadline:
            time.sleep(1.0)
        return {"ok": True, **self._job_view(job, log_lines=log_lines)}

    def _pipeline_view(self) -> dict[str, Any] | None:
        run = _settled_pipeline_run(self.project_root)
        if run is None:
            return None
        end = run.get("finished_at") or time.time()
        return {
            "stages": run.get("stages"),
            "current_stage": run.get("current"),
            "status": run.get("outcome") or "running",
            "elapsed_seconds": round(end - run["started_at"]),
        }

    @staticmethod
    def _job_view(job: JobState, *, log_lines: int) -> dict[str, Any]:
        from bfs2.ui.streamlit_app.stage_jobs import JOB_PAGES

        own = next((k for k, v in JOB_STAGES.items() if v == job.stage), None)
        page, label = JOB_PAGES.get(job.stage, ("home", job.stage))
        view: dict[str, Any] = {
            "job": own or job.stage,
            "started_by": "claude (background)" if own else "page",
            "page": page,
            "label": label,
            "status": job.status,
            "progress": f"{job.completed}/{job.total}",
            "current": job.current,
            "elapsed_seconds": round(job.elapsed()),
            "log_tail": [m.text for m in job.messages()[-max(0, log_lines) :]],
        }
        if job.stop_requested and job.is_active:
            view["stop_requested"] = True
        if not job.is_active:
            view["result"] = json_safe(job.result)
            result = view["result"] if isinstance(view["result"], dict) else {}
            if "steps_enabled" in result:  # a preprocessing page job
                inner = result.get("result")
                if isinstance(inner, dict) and inner.get("channels_processed") == []:
                    # Never filled by the orchestrator, so it always read as "processed no channels".
                    inner.pop("channels_processed")
                metrics = result.get("summary_metrics") or {}
                view["preprocessing"] = preprocessing_report(
                    result["steps_enabled"],
                    metrics.get("stages_run"),
                    succeeded=job.status == "completed" and bool(result.get("success")),
                )
            if job.error:
                view["error"] = job.error
            if job.traceback:
                view["traceback_tail"] = job.traceback.strip().splitlines()[-6:]
        return view


__all__ = [
    "BUTTONS",
    "JOB_STAGES",
    "PARAM_STAGE_PAGES",
    "TOOL_BUTTONS",
    "AssistantTools",
    "ParamChange",
    "coerce_param_value",
    "json_safe",
    "param_kind",
    "press_refusal",
]
