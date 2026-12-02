"""
Profiling page for BFS2 Streamlit UI.

Turns a project's feature table into well-level Cell Painting profiles, corrects batch effects and
scores the copairs retrieval tasks (PNSB / PNSBW / NSCB) of Abdelmoula et al. (Nature Methods
2026). Every widget is a ``prof_*`` row of ``processing_parameters.csv``, so ``bfs profile`` and
``bfs batch --stages profiling`` run exactly what this page shows. The run itself goes through
``start_or_attach`` and survives a page reload.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from ..background_jobs import JobState
from ..params import reload_params_from_csv, set_param
from ..stage_jobs import active_job, render_job_panel, start_or_attach
from ..state import add_completed_stage, get_state, set_state
from ..state_manager import sm
from ..ui_kit import page_header, run_bar, section, subsection

logger = logging.getLogger(__name__)

STAGE = "profiling"


def _save_step_list(key: str, empty: str = "none"):
    """on_change for a list multiselect: an empty selection saves ``empty``, never a blank cell.

    The app-wide CSV -> widget sync reads a blank cell as "use the default", so a cleared
    selection came back as the default on the next load while the run read the blank cell its
    own way -- the page showed settings that never ran. Step lists save ``none``; the feature
    families save ``all``, which is what an empty selection runs.
    """

    def _callback() -> None:
        if st.session_state.get("_widget_callbacks_paused", False) or key not in st.session_state:
            return
        set_param(key, ",".join(st.session_state[key]) or empty, save=True)

    return _callback


def feature_table_summary(path: Path) -> dict[str, int] | None:
    """Rows and column counts per feature family of a feature table, or None when it is unreadable."""
    from bfs2.io.plate_metadata import METADATA_PREFIX
    from bfs2.profiling.pipeline import FAMILY_PREFIXES

    try:
        if path.is_dir() or path.suffix == ".parquet":
            import pyarrow.parquet as pq

            parts = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
            if not parts:
                return None
            metas = [pq.read_metadata(part) for part in parts]
            names, rows = list(metas[0].schema.names), sum(m.num_rows for m in metas)
        elif path.suffix == ".csv":
            names, rows = list(pd.read_csv(path, nrows=0).columns), -1
        else:
            return None
    except (OSError, ValueError) as exc:
        logger.debug("Cannot read %s: %s", path, exc)
        return None
    summary = {"rows": rows, "metadata": sum(str(c).startswith(METADATA_PREFIX) for c in names)}
    summary |= {family: sum(str(c).startswith(prefix) for c in names) for family, prefix in FAMILY_PREFIXES.items()}
    return summary


def render_profiling_page() -> None:
    """Render the Profiling page."""
    from bfs2.adapters.params_adapter import params_to_profiling_request
    from bfs2.profiling.pipeline import PROFILING_DIRNAME, resolve_feature_table
    from bfs2.types.requests import (
        PROFILING_CORRECTIONS,
        PROFILING_EMBEDDINGS,
        PROFILING_FEATURE_FAMILIES,
        PROFILING_TASKS,
    )

    page_header(
        "Profile",
        subtitle=(
            "Well-level profiles, batch correction and retrieval metrics (PNSB, PNSBW, NSCB) from the "
            "feature table. Needs the plate columns (`Metadata_Plate`, `Metadata_Well`) from the features stage."
        ),
        icon="hub",
    )
    project_root = Path(get_state("project_root", "project"))

    section("Input")
    sm.text_input(
        "Feature table",
        "prof_feature_table",
        default="",
        placeholder="features/features.parquet",
        help="Blank = the project's features/features.parquet. Relative paths are under the project.",
    )
    preview = params_to_profiling_request({"prof_feature_table": str(sm.get("prof_feature_table") or "")}, project_root)
    table = resolve_feature_table(preview)
    summary = feature_table_summary(table) if table.exists() else None
    if summary is None:
        st.warning(f"No readable feature table at `{table}`. Run the Features stage first.")
    else:
        rows = f"{summary['rows']:,} rows, " if summary["rows"] >= 0 else ""
        st.caption(
            f"`{table}`: {rows}{summary['cp']} cp_, {summary['gpu']} gpu_, {summary['emb']} emb_ columns, "
            f"{summary['metadata']} Metadata_ columns"
        )
    sm.multiselect(
        "Feature families",
        "prof_feature_families",
        options=list(PROFILING_FEATURE_FAMILIES),
        default=["all"],
        on_change=_save_step_list("prof_feature_families", empty="all"),
        help="cp = CellProfiler (cp_*), gpu = BFS GPU features (gpu_*), emb = SSL embeddings (emb_*).",
    )

    section("Profiles and correction")
    c1, c2 = st.columns(2)
    with c1:
        sm.selectbox("Profile level", "prof_aggregation_level", options=["well", "site"], default="well")
    with c2:
        sm.selectbox("Statistic", "prof_aggregation_statistic", options=["median", "mean"], default="median")
    sm.multiselect(
        "Batch correction",
        "prof_corrections",
        options=list(PROFILING_CORRECTIONS),
        default=[],
        on_change=_save_step_list("prof_corrections"),
        help=(
            "Always run in the paper's order: SSL embeddings sphering -> MAD -> Harmony; hand-crafted features "
            "MAD -> feature selection -> sphering -> Harmony. Sphering needs more control wells than features; "
            "Harmony needs `pip install bfs2[harmony]` (GPL-3.0)."
        ),
    )
    sm.checkbox(
        "Feature selection (hand-crafted columns)",
        "prof_feature_selection",
        default=True,
        help="pycytominer: drop NA / outlier / low-variance / correlated / blocklisted cp_ and gpu_ columns.",
    )

    section("Retrieval")
    c1, c2 = st.columns(2)
    with c1:
        sm.text_input(
            "Perturbation column(s)",
            "prof_perturbation_column",
            default="Metadata_broad_sample",
            help="Comma-separated; the first non-empty one per well names its perturbation.",
        )
        sm.text_input("Batch column", "prof_batch_column", default="Metadata_Batch")
        sm.text_input("Annotation column (NSCB)", "prof_annotation_column", default="Metadata_paper_target")
    with c2:
        sm.text_input("Control column", "prof_control_column", default="Metadata_control_type")
        sm.text_input(
            "Control label",
            "prof_control_label",
            default="negcon",
            help="Control wells fit the sphering and are never retrieved.",
        )
        sm.multiselect(
            "Tasks", "prof_tasks", options=list(PROFILING_TASKS), default=[], on_change=_save_step_list("prof_tasks")
        )
    with st.expander("Statistics and maps"):
        c1, c2, c3 = st.columns(3)
        with c1:
            sm.number_input("Null size", "prof_null_size", default=100_000, min_value=1, step=10_000)
            sm.selectbox("AP engine", "prof_engine", options=["dense", "copairs"], default="dense")
        with c2:
            sm.number_input(
                "FDR threshold",
                "prof_fdr_threshold",
                default=0.05,
                min_value=0.001,
                max_value=0.5,
                step=0.01,
                format="%.3f",
            )
            sm.number_input("Seed", "prof_seed", default=0, min_value=0, step=1)
        with c3:
            sm.text_input("mAP thresholds", "prof_map_thresholds", default="0.25,0.5,0.75,0.95")
            sm.multiselect(
                "2-D maps",
                "prof_embedding_methods",
                options=list(PROFILING_EMBEDDINGS),
                default=[],
                on_change=_save_step_list("prof_embedding_methods"),
            )

    render_job_panel(STAGE, project_root, label="profiling", stoppable=False)
    bar = run_bar("run_profiling_btn", run_label="Run Profiling", run_disabled=summary is None)
    if bar.run:
        run_profiling_action(project_root)

    _render_outputs(project_root / PROFILING_DIRNAME, str(sm.get("prof_control_column") or ""))


def run_profiling_action(project_root: Path) -> None:
    """Start (or attach to) the profiling job from the SAVED prof_* rows."""
    from bfs2.adapters.params_adapter import params_to_profiling_request

    if active_job(STAGE, project_root) is not None:
        st.warning("Profiling is already running for this project; its progress is shown above.")
        return
    try:
        request = params_to_profiling_request(reload_params_from_csv(), project_root)
    except ValueError as exc:
        st.error(f"Invalid profiling settings: {exc}")
        return

    def _profiling_worker(job: JobState) -> dict:
        return profiling_worker(job, request)

    start_or_attach(
        STAGE,
        project_root,
        _profiling_worker,
        on_complete=_profiling_on_complete,
        render_summary=_render_profiling_summary,
        label="profiling",
    )


def profiling_worker(job: JobState, request) -> dict:
    """Run the stage on the job thread. No Streamlit calls in here."""
    from bfs2.api import run_profiling

    def _progress(stage: str, current: int, total: int, message: str = "") -> None:
        job.update(completed=current, total=total, current=message or stage)

    result = run_profiling(request, progress_callback=_progress, output_callback=lambda m: job.log("info", m))
    if not result.success:
        raise RuntimeError(result.error_message or "profiling failed")
    return {"ok": True, "result": result.to_dict()}


def _profiling_on_complete(job: JobState) -> None:
    if job.status == "completed" and "result" in job.result:
        set_state("profiling_result", job.result["result"])
        add_completed_stage(STAGE)


def _render_profiling_summary(job: JobState) -> None:
    result = job.result.get("result", {})
    if result:
        st.success(f"Profiling complete: {result['n_profiles']} profiles, {result['n_features']} features")


def _render_outputs(out_dir: Path, control_column: str) -> None:
    metrics_path = out_dir / "metrics_summary.csv"
    if not metrics_path.exists():
        return
    section("Results")
    st.caption(f"`{out_dir}`")
    metrics = pd.read_csv(metrics_path)
    st.dataframe(metrics, hide_index=True)
    strata = out_dir / "PNSB_by_batch_count.csv"
    if strata.exists():
        subsection("PNSB by number of batches")
        st.dataframe(pd.read_csv(strata), hide_index=True)
    for method in ("umap", "tsne"):
        path = out_dir / f"embedding_{method}.csv"
        if not path.exists():
            continue
        coords = pd.read_csv(path)
        subsection(f"{method.upper()} of the profiles")
        color = control_column if control_column in coords.columns else None
        if color is not None:
            coords[color] = coords[color].fillna("treated")
        st.scatter_chart(coords, x=f"{method}_1", y=f"{method}_2", color=color)
