"""
Batch-effect QC report panel, drawn on the Visualize page under the Data Viewer block.

Builds ``bfs qc_report`` over the current project plus any others the user picks: projects in
the same parent folder, or any absolute folder. Every setting is a ``qc_*`` row of
``processing_parameters.csv`` bound through ``sm.*`` and read back through
``params_to_qc_report_request``, so the panel and ``bfs qc_report`` run the same settings. The
project list, the per-project batch labels and the report folder are choices for one run, so
they stay in the session and are never written to the CSV.

The report runs as a background job (``start_or_attach``) and survives a page reload. Its
summary shows the overall grade, the grade of each feature group, the batch classifier and the
top recommendations, with buttons to open the HTML report or its folder and to download it.
Nothing is written into any project except the report folder (``<first project>/qc_reports``
unless another folder is given).
"""

from __future__ import annotations

import csv
import hashlib
import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st

from ..background_jobs import JobState
from ..params import reload_params_from_csv, set_param
from ..stage_jobs import active_job, render_job_panel, start_or_attach
from ..state import set_state
from ..state_manager import sm
from ..ui_kit import run_bar, subsection

if TYPE_CHECKING:
    from bfs2.types.requests import QCReportRequest

logger = logging.getLogger(__name__)

__all__ = [
    "build_qc_report_request",
    "has_features_table",
    "parse_project_paths",
    "qc_report_worker",
    "render_qc_report_panel",
    "resolve_qc_projects",
    "sibling_projects",
]

STAGE = "qc_report"
LABEL = "QC report"
#: Folders next to the project inspected for a features table (a share's root can hold hundreds).
MAX_SIBLING_DIRS = 300
#: The report HTML is offered as a download up to this size (it embeds plotly.js, ~5 MB).
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
TOP_RECOMMENDATIONS = 3

# Session-only widget keys: per-run choices, never CSV rows (none ends in a suffix that
# sync_widget_state_from_params deletes, such as _sel or _select).
SIBLINGS_KEY = "qcr_siblings"
EXTRA_ROOTS_KEY = "qcr_extra_roots"
OUTPUT_DIR_KEY = "qcr_output_dir"
RUN_KEY = "qcr_run_btn"

_GRADE_ORDER = ("severe", "moderate", "mild", "none", "n/a")
_GRADE_ALERT = {"severe": "error", "moderate": "warning", "mild": "info", "none": "success"}


# --------------------------------------------------------------------------- projects
def has_features_table(root: Path) -> bool:
    """True when ``root/features`` holds a table the Data Viewer (and so the report) reads."""
    from bfs2.analytics.track_data import _resolve_features

    try:
        return bool(_resolve_features(root)[2])
    except OSError:
        return False


def sibling_projects(project_root: Path, limit: int = MAX_SIBLING_DIRS) -> list[Path]:
    """Projects with a features table in ``project_root``'s parent folder (itself excluded), by name.

    Only the first ``limit`` folders (by name) are inspected, so the root of a large share does not
    stall the page. Hidden folders are skipped.
    """
    parent = project_root.parent
    try:
        folders = sorted(
            (p for p in parent.iterdir() if not p.name.startswith((".", "$")) and p.is_dir()),
            key=lambda p: p.name.lower(),
        )
    except OSError as exc:
        logger.debug("Cannot list %s: %s", parent, exc)
        return []
    return [p for p in folders[:limit] if p != project_root and has_features_table(p)]


def parse_project_paths(text: str) -> list[Path]:
    """Project folders typed one per line or ``;``-separated (the CLI's ``--project_roots``); quotes stripped."""
    parts = (part.strip().strip("'\"").strip() for line in text.splitlines() for part in line.split(";"))
    return [Path(part) for part in parts if part]


def project_problem(root: Path, chain: str) -> str | None:
    """Why ``root`` cannot go into the report, or None."""
    from bfs2.analytics.multi_store import available_chains

    if not root.is_absolute():
        return f"`{root}` is not an absolute folder; give the full path."
    if not root.is_dir():
        return f"`{root}` is not a folder."
    if not has_features_table(root):
        return f"`{root.name}` has no features table in `features/`; run the Features stage there first."
    if chain:
        chains = available_chains(root)
        if chain not in chains:
            return (
                f"`{root.name}` has no `{chain}` features table (it has: {', '.join(chains) or 'none named by chain'}). "
                "Pick a chain every project has, or clear the Chain setting."
            )
    return None


@st.cache_data(ttl=30, show_spinner=False)
def _cached_project_problem(root: str, chain: str) -> str | None:
    return project_problem(Path(root), chain)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_sibling_projects(project_root: str) -> list[str]:
    return [str(p) for p in sibling_projects(Path(project_root))]


def resolve_qc_projects(
    current: Path, siblings: Sequence[Path], extra: Sequence[Path], chain: str
) -> tuple[list[Path], list[str]]:
    """The distinct project roots (current first) and every reason one of them cannot be read."""
    roots: list[Path] = []
    for root in (current, *siblings, *extra):
        # Path equality is case-insensitive on Windows, which is what "the same folder" means there.
        if root not in roots:
            roots.append(root)
    problems = [problem for root in roots if (problem := _cached_project_problem(str(root), chain))]
    return roots, problems


# --------------------------------------------------------------------------- batches and request
def batch_labels_from_rows(roots: Sequence[Path], labels: Sequence[Any]) -> dict[str, str]:
    """``{project root: batch}`` for every project given a non-blank label (rows in ``roots`` order)."""
    out: dict[str, str] = {}
    for root, label in zip(roots, labels, strict=True):
        text = "" if label is None else str(label).strip()
        if text and text.lower() != "nan":
            out[str(root)] = text
    return out


def batch_label_problem(roots: Sequence[Path], labels: Mapping[str, str]) -> str | None:
    """Why the per-project batch labels cannot define the batches, or None (no labels is fine)."""
    if not labels:
        return None
    if len(labels) < len(roots):
        return "Give every project a batch label, or clear them all to use the Batch columns setting."
    if len(set(labels.values())) < 2:
        return "The batch labels name a single batch; a QC report compares two or more batches."
    return None


def write_batch_map(path: Path, labels: Mapping[str, str]) -> Path:
    """Write ``labels`` as the ``project,batch`` CSV that ``qc_batch_map`` names (project = full path)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["project", "batch"])
        writer.writerows(labels.items())
    return path


def build_qc_report_request(
    params: Mapping[str, str], roots: Sequence[Path], output_dir: Path | None, batch_map: Path | None
) -> QCReportRequest:
    """The QCReportRequest ``bfs qc_report`` would build from these rows.

    ``batch_map`` (the per-project labels typed in the panel) defines the batches for this run, so
    it replaces ``qc_batch_columns``/``qc_batch_map`` here without changing the saved rows.
    """
    from bfs2.adapters.params_adapter import params_to_qc_report_request

    rows = dict(params)
    if batch_map is not None:
        rows.update(qc_batch_columns="auto", qc_batch_map=str(batch_map))
    return params_to_qc_report_request(rows, list(roots), output_dir)


# --------------------------------------------------------------------------- the job
def job_progress(job: JobState) -> Callable[[str, int, int, str], None]:
    """``run_qc_report``'s progress callback: its own steps move the bar, the engine's inner steps only the text."""

    def _progress(stage: str, current: int, total: int, message: str = "") -> None:
        if stage == STAGE:
            job.update(completed=current, total=total, current=message or stage)
        else:
            job.update(current=f"{message or stage} ({current}/{total})")

    return _progress


def qc_report_worker(
    job: JobState, request: QCReportRequest, batch_labels: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Run the report on the job thread. No Streamlit calls in here."""
    from bfs2.api import run_qc_report

    if batch_labels and request.batch_map is not None:
        write_batch_map(request.batch_map, batch_labels)
        job.log("info", f"Batch labels written to {request.batch_map}")
    result = run_qc_report(request, progress_callback=job_progress(job), output_callback=lambda m: job.log("info", m))
    if not result.success:
        raise RuntimeError(result.error_message or "the QC report failed")
    return {"ok": True, "result": result.to_dict()}


def _qc_report_on_complete(job: JobState) -> None:
    if job.status == "completed" and "result" in job.result:
        set_state("qc_report_result", job.result["result"])


def run_qc_report_action(
    project_root: Path, roots: Sequence[Path], output_dir: Path | None, batch_labels: Mapping[str, str]
) -> None:
    """Start (or attach to) the QC report job from the SAVED qc_* rows."""
    if active_job(STAGE, project_root) is not None:
        st.warning("A QC report is already running for this project; its progress is shown above.")
        return
    batch_map = None
    if batch_labels:
        folder = output_dir or roots[0] / "qc_reports"
        batch_map = folder / f"qc_batch_map_{datetime.now():%Y%m%d_%H%M%S}.csv"
    try:
        request = build_qc_report_request(reload_params_from_csv(), roots, output_dir, batch_map)
    except (ValueError, KeyError) as exc:
        st.error(f"Invalid QC report settings: {exc}")
        return
    labels = dict(batch_labels)

    def _worker(job: JobState) -> dict[str, Any]:
        return qc_report_worker(job, request, labels)

    start_or_attach(
        "qc_report",
        project_root,
        _worker,
        on_complete=_qc_report_on_complete,
        render_summary=_render_qc_summary,
        label=LABEL,
    )


# --------------------------------------------------------------------------- the summary
def qc_headline(result: Mapping[str, Any]) -> tuple[str, str]:
    """``(alert kind, markdown)`` of the overall grade and what the report covered."""
    grade = str(result.get("overall_grade") or "n/a")
    group = result.get("overall_group")
    text = (
        f"Overall batch effect: **{grade}**"
        + (f" (worst feature group: {group})" if group else "")
        + f". {result.get('n_batches', 0)} batches, {int(result.get('n_objects') or 0):,} objects, "
        f"{result.get('n_features_scored', 0)} features scored."
    )
    return _GRADE_ALERT.get(grade, "info"), text


def qc_detail_lines(result: Mapping[str, Any]) -> list[str]:
    """The per-grade group counts, the batch classifier and what the report lists beyond this summary."""
    lines = []
    counts = result.get("severity_counts") or {}
    ordered = [g for g in _GRADE_ORDER if g in counts] + sorted(g for g in counts if g not in _GRADE_ORDER)
    if ordered:
        lines.append("Feature groups by grade: " + ", ".join(f"{counts[g]} {g}" for g in ordered))
    accuracy, chance = result.get("batch_classifier_balanced_accuracy"), result.get("chance_accuracy")
    if accuracy is not None and chance is not None:
        lines.append(
            f"A classifier tells the batches apart with balanced accuracy {accuracy:.2f} (chance {chance:.2f})."
        )
    n_warnings, n_skipped = len(result.get("warnings") or ()), len(result.get("skipped_sections") or {})
    if n_warnings or n_skipped:
        lines.append(f"{n_warnings} warning(s) and {n_skipped} skipped section(s) are listed in the report.")
    return lines


def top_recommendations(result: Mapping[str, Any], n: int = TOP_RECOMMENDATIONS) -> list[Mapping[str, Any]]:
    """The first ``n`` recommendations that call for an action; the first one when none does."""
    recommendations = list(result.get("recommendations") or ())
    actionable = [r for r in recommendations if r.get("action_kind") != "none"]
    return actionable[:n] if actionable else recommendations[:1]


def open_local_path(path: Path) -> bool:
    """Open a file or folder with the default application of the machine running BFS2."""
    import webbrowser

    try:
        return bool(webbrowser.open(path.resolve().as_uri()))
    except (OSError, ValueError, webbrowser.Error) as exc:
        logger.warning("Could not open %s: %s", path, exc)
        return False


def report_download(path: Path, max_bytes: int = MAX_DOWNLOAD_BYTES) -> Callable[[], bytes] | None:
    """A deferred reader of ``path`` for ``st.download_button``, or None when it is missing or too large."""
    try:
        size = path.stat().st_size
    except OSError:
        return None
    return path.read_bytes if size <= max_bytes else None


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def render_qc_result(result: Mapping[str, Any]) -> None:
    """Draw a finished report's summary, top recommendations and open/download controls."""
    kind, headline = qc_headline(result)
    getattr(st, kind)(headline)
    for line in qc_detail_lines(result):
        st.caption(line)

    from bfs2.analytics.batch_qc.recommend import COMMAND_SHELL, command_shell_label

    recommendations = top_recommendations(result)
    if recommendations:
        st.markdown("**Top recommendations**")
    for index, rec in enumerate(recommendations, start=1):
        st.markdown(f"{index}. **{rec.get('title', '')}**: {rec.get('plain_text', '')}")
        if rec.get("cli"):
            cli = str(rec["cli"])
            # Named and highlighted by the shell the command was quoted for (PowerShell on Windows).
            shell = command_shell_label(cli)
            if shell:
                st.caption(f"{shell}:")
            st.code(cli, language="powershell" if COMMAND_SHELL == "powershell" else "bash")
    remaining = len(result.get("recommendations") or ()) - len(recommendations)
    if remaining > 0:
        st.caption(f"{remaining} more recommendation(s) in the report.")

    folder = Path(result["output_dir"]) if result.get("output_dir") else None
    html = Path(result["html_path"]) if result.get("html_path") else None
    if folder is None:
        return
    st.code(str(html or folder), language=None)
    key = _key(str(folder))
    with st.container(horizontal=True):
        if html is not None and st.button("Open report", key=f"qcr_open_report_{key}", icon=":material/open_in_new:"):
            if not open_local_path(html):
                st.warning(f"Could not open the report; open `{html}` in a browser.")
        if st.button("Open folder", key=f"qcr_open_folder_{key}", icon=":material/folder_open:"):
            if not open_local_path(folder):
                st.warning(f"Could not open `{folder}`; open it in your file browser.")
        data = report_download(html) if html is not None else None
        if data is not None:
            st.download_button(
                "Download report.html",
                data=data,
                file_name=f"{folder.name}.html",
                mime="text/html",
                key=f"qcr_download_{key}",
                on_click="ignore",
                icon=":material/download:",
            )
    if html is not None and data is None and html.exists():
        st.caption(f"The report is over {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MiB, so it is not offered as a download.")


def _render_qc_summary(job: JobState) -> None:
    result = job.result.get("result") or {}
    if result:
        render_qc_result(result)


# --------------------------------------------------------------------------- the panel
def _save_list(key: str, empty: str) -> Callable[[], None]:
    """on_change for a list multiselect: an empty selection saves ``empty``, never a blank cell.

    The app-wide CSV sync reads a blank cell as the registry default, so a cleared selection
    would come back as the default while the run reads the blank cell its own way.
    """

    def _callback() -> None:
        if st.session_state.get("_widget_callbacks_paused", False) or key not in st.session_state:
            return
        set_param(key, ",".join(st.session_state[key]) or empty, save=True)

    return _callback


def _list_state(key: str) -> None:
    """The app-wide CSV sync hydrates a comma list as ONE string; a multiselect needs the list."""
    value = st.session_state.get(key)
    if isinstance(value, str):
        st.session_state[key] = [v.strip() for v in value.split(",") if v.strip() not in {"", "none"}]


def _render_settings(chains_hint: str) -> None:
    from bfs2.types.requests import CORRECTION_METHODS, EMBEDDING_METHODS, QC_HASH_INPUTS, QC_REPORT_FORMATS

    c1, c2 = st.columns(2)
    with c1:
        sm.text_input(
            "Chain",
            "qc_chain",
            default="",
            help="Preprocessing chain of the features table read in every project, e.g. BROffsetCorrected_Crop. "
            "Blank reads each project's main table. " + chains_hint,
        )
        sm.text_input(
            "Feature families",
            "qc_feature_families",
            default="all",
            help="gpu, cp, emb or emb:<model>, comma-separated, or all.",
        )
        sm.text_input(
            "Biology columns",
            "qc_biology_columns",
            default="",
            help="Columns holding the biology a correction must keep (treatment, predicted_class), comma-separated. "
            "auto picks those with values in every batch; blank turns the confounding check off.",
        )
        sm.text_input(
            "Unit column",
            "qc_unit_column",
            default="scene_key",
            help="Unit nested in a batch (scene_key or a well column).",
        )
        sm.text_input(
            "Bridge column",
            "qc_bridge_column",
            default="Metadata_Well",
            help="Values imaged in two or more batches are bridges: the only evidence that separates a technical "
            "shift from biology.",
        )
        sm.text_input(
            "Control column",
            "qc_control_column",
            default="",
            help="Negative-control rows; set with the label or leave both blank.",
        )
        sm.text_input("Control label", "qc_control_label", default="")
        sm.text_input(
            "Classifier run",
            "qc_predictions_name",
            default="",
            help="Whose predicted_class is read; blank = the newest.",
        )
    with c2:
        sm.number_input(
            "Cells per batch",
            "qc_max_cells_per_batch",
            default=3000,
            min_value=100,
            step=500,
            help="Seeded sample per batch.",
        )
        sm.text_input(
            "Epsilon-squared cut-offs", "qc_eps2_thresholds", default="0.01,0.06,0.14", help="Mild, moderate, severe."
        )
        sm.text_input(
            "Unit omega-squared cut-offs",
            "qc_unit_omega2_thresholds",
            default="0.1,0.25,0.5",
            help="Mild, moderate, severe.",
        )
        sm.text_input(
            "Classifier skill cut-offs",
            "qc_classifier_skill_thresholds",
            default="0.1,0.3,0.6",
            help="Mild, moderate, severe.",
        )
        for key in ("qc_candidate_corrections", "qc_embedding_methods", "qc_report_formats"):
            _list_state(key)
        sm.multiselect(
            "Corrections to try",
            "qc_candidate_corrections",
            options=list(CORRECTION_METHODS),
            default=[],
            on_change=_save_list("qc_candidate_corrections", "none"),
            help="Tried on the QC sample and re-scored before one is recommended; none recommends without trying. "
            "control_robust_z, ratio_control and sphering need the control column; harmony needs the opt-in "
            "bfs2[harmony] extra (GPL-3.0).",
        )
        sm.multiselect(
            "Maps",
            "qc_embedding_methods",
            options=list(EMBEDDING_METHODS),
            default=[],
            on_change=_save_list("qc_embedding_methods", "none"),
            help="The report draws PCA; other methods are listed as skipped.",
        )
        sm.multiselect(
            "Files",
            "qc_report_formats",
            options=list(QC_REPORT_FORMATS),
            default=["html", "json", "csv"],
            on_change=_save_list("qc_report_formats", "html,json,csv"),
            help="The PDF is printed from the HTML in a browser.",
        )
        sm.selectbox(
            "Input fingerprint",
            "qc_hash_inputs",
            options=list(QC_HASH_INPUTS),
            default="fast",
            help="fast: size, mtime, first and last MiB; full: sha256 of each table; none.",
        )
        sm.number_input("Seed", "qc_seed", default=0, min_value=0, step=1)
        sm.checkbox("Classifier transfer between batches", "qc_run_classifier_gap", default=True)
        sm.text_input("Title", "qc_title", default="", help="Blank = derived from the projects.")


def _render_batch_labels(roots: Sequence[Path]) -> dict[str, str]:
    """A per-project batch label editor (two or more projects); returns the labels typed."""
    import pandas as pd

    st.caption(
        "Optional: label each project with its batch (instrument, date, plate). Labels define the batches "
        "for this run in place of Batch columns and Batch map."
    )
    table = pd.DataFrame({"project": [r.name for r in roots], "batch": [""] * len(roots)})
    edited = st.data_editor(
        table,
        key=f"qcr_batch_labels_{_key('|'.join(str(r) for r in roots))}",
        disabled=["project"],
        hide_index=True,
        width="stretch",
    )
    return batch_labels_from_rows(roots, list(edited["batch"]))


def _output_dir() -> tuple[Path | None, str | None]:
    text = str(st.session_state.get(OUTPUT_DIR_KEY) or "").strip().strip("'\"")
    if not text:
        return None, None
    path = Path(text)
    if not path.is_absolute():
        return None, f"Report folder `{text}` is not an absolute path; give the full folder or leave it blank."
    return path, None


def render_qc_report_panel(project_root: Path) -> None:
    """Draw the QC report controls, the background job and its summary for ``project_root``."""
    subsection(
        "QC report",
        help="Grades how much the features differ between batches (projects, instruments, dates or scenes), "
        "with effect sizes and the cut-off next to every grade, and recommends a correction. Same as `bfs qc_report`.",
    )
    st.caption(
        "One project gives a per-scene QC; several give a cross-project batch QC. The projects are only read; "
        "the report folder goes to `<first project>/qc_reports` unless you choose another."
    )

    siblings = [Path(p) for p in _cached_sibling_projects(str(project_root))]
    by_name = {p.name: p for p in siblings}
    if SIBLINGS_KEY in st.session_state:
        st.session_state[SIBLINGS_KEY] = [n for n in st.session_state[SIBLINGS_KEY] if n in by_name]

    with st.expander("Projects and batches", icon=":material/folder_copy:"):
        st.caption(f"Always included: `{project_root}`")
        st.multiselect(
            "Projects in the same folder",
            options=list(by_name),
            key=SIBLINGS_KEY,
            help=f"Folders in `{project_root.parent}` that have a features table.",
        )
        st.text_area(
            "Other project folders",
            key=EXTRA_ROOTS_KEY,
            placeholder="One absolute folder per line (or ';'-separated)",
            height=80,
        )
        chain = str(sm.get("qc_chain") or "").strip()
        roots, problems = resolve_qc_projects(
            project_root,
            [by_name[n] for n in st.session_state.get(SIBLINGS_KEY) or []],
            parse_project_paths(str(st.session_state.get(EXTRA_ROOTS_KEY) or "")),
            chain,
        )
        sm.text_input(
            "Batch columns",
            "qc_batch_columns",
            default="auto",
            help="Columns whose combined value is the batch, comma-separated (dataset_id = one batch per project), "
            "or auto: harvested instrument + acquisition date when they differ, else one batch per project, "
            "else per scene.",
        )
        sm.text_input(
            "Batch map",
            "qc_batch_map",
            default="",
            help="CSV with columns project,batch grouping projects into batches (relative to the first project; "
            "needs Batch columns = auto).",
        )
        labels = _render_batch_labels(roots) if len(roots) > 1 else {}

    with st.expander("Report settings", icon=":material/tune:"):
        _render_settings(
            "This project's chains: " + (", ".join(_project_chains(project_root)) or "none named by chain") + "."
        )
        st.text_input(
            "Report folder",
            key=OUTPUT_DIR_KEY,
            placeholder=str(project_root / "qc_reports"),
            help="Where the report folder is written. Blank = qc_reports in the first project; never inside features/.",
        )

    output_dir, output_problem = _output_dir()
    label_problem = batch_label_problem(roots, labels)
    blockers = [*problems, *(p for p in (output_problem, label_problem) if p)]
    st.caption(f"{len(roots)} project(s): " + ", ".join(f"`{r.name}`" for r in roots))
    if labels and not label_problem:
        st.caption("The batch labels define the batches for this run; Batch columns and Batch map are not used.")
    for blocker in blockers:
        st.warning(blocker)

    render_job_panel(STAGE, project_root, label=LABEL, stoppable=False)
    bar = run_bar(RUN_KEY, run_label="Build QC report", run_disabled=bool(blockers))
    if bar.run:
        run_qc_report_action(project_root, roots, output_dir, labels)


def _project_chains(root: Path) -> list[str]:
    from bfs2.analytics.multi_store import available_chains

    try:
        return available_chains(root)
    except OSError:
        return []
