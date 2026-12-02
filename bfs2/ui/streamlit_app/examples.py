"""Guide discovery only; reading a recipe never changes a project's settings."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from bfs2 import __version__

from .ui_kit import page_header, section

DOCS_BASE_URL = f"https://allencell.github.io/biofile-segmentation/{__version__}"


@dataclass(frozen=True)
class WorkflowGuide:
    slug: str
    title: str
    audience: str
    dimensions: str
    outcome: str


# These are discovery summaries of the README recipes, not executable presets.
# Keep the written instructions in docs/workflows/training/.
WORKFLOW_GUIDES = (
    WorkflowGuide(
        "3d-spheroid-thickness-pipeline",
        "Measure 3D spheroid wall thickness",
        "Reproduce a pipeline",
        "3D",
        "Measure shell thickness and lumen geometry from segmented spheroids.",
    ),
    WorkflowGuide(
        "40x-spinning-disk-seg-track",
        "Segment and track live cells",
        "Run pretrained models",
        "3D + time",
        "Turn a spinning-disk time series into nuclei masks and per-track measurements.",
    ),
    WorkflowGuide(
        "labelfree-finetune-nuclei",
        "Fine-tune a label-free nuclei model",
        "Train or fine-tune a model",
        "3D",
        "Train fluorescence prediction from paired brightfield and nuclear images.",
    ),
    WorkflowGuide(
        "labelfree-finetune-cell",
        "Fine-tune a label-free cell model",
        "Train or fine-tune a model",
        "3D",
        "Adapt cell or membrane fluorescence prediction to your imaging setup.",
    ),
    WorkflowGuide(
        "zeiss-20x-labelfree-epithelium",
        "Measure label-free epithelium",
        "Run pretrained models",
        "3D",
        "Predict fluorescence from brightfield, then measure cells and epithelial thickness.",
    ),
    WorkflowGuide(
        "fixed-cell-immunostain",
        "Quantify fixed-cell immunostains",
        "Run pretrained models",
        "3D",
        "Measure antibody-channel intensities for individual segmented cells.",
    ),
    WorkflowGuide(
        "mitotic-classification",
        "Classify mitotic events",
        "Reproduce a pipeline",
        "3D + time",
        "Combine tracking, features and a trained classifier to identify cell states.",
    ),
    WorkflowGuide(
        "lls-seg-track",
        "Track lattice light-sheet volumes",
        "Reproduce a pipeline",
        "3D + time",
        "Segment nuclei and inspect trajectories in a lattice light-sheet time series.",
    ),
    WorkflowGuide(
        "seg-cell-sorting-plugin",
        "Sort cells by measured phenotype",
        "Reproduce a pipeline",
        "3D",
        "Group segmented cells into named populations using measured features.",
    ),
    WorkflowGuide(
        "tune-grid-search",
        "Compare pipeline parameters",
        "Reproduce a pipeline",
        "Any stage",
        "Compare parameter combinations against an existing project and inspect ranked results.",
    ),
)


def render_examples_page():
    page_header("Learn & Examples", subtitle="Choose a scientific goal and follow its written workflow alongside BFS.")
    st.caption(f"Guides for BFS {__version__}. Workflow guidance and model training are listed separately below.")
    st.info(
        "Every guide below has a generated example pack. `bfs examples prepare bfs-examples` writes one, "
        "and `bfs examples dry-run bfs-examples` runs and checks it. The packs are small synthetic volumes: "
        "they exercise the real CPU stages, but they do not run neural segmentation or label-free inference "
        "and they say nothing about accuracy on your own microscope."
    )
    st.code("bfs examples prepare bfs-examples\nbfs examples dry-run bfs-examples", language="bash")
    st.link_button("Start with the GUI basics", f"{DOCS_BASE_URL}/workflows/gui-to-batch.html")

    section("Workflow guides")
    audiences = ("Explore all workflows", "Run pretrained models", "Train or fine-tune a model", "Reproduce a pipeline")
    if st.session_state.get("examples_audience") not in audiences:
        st.session_state["examples_audience"] = audiences[0]
    audience = st.selectbox("I want to", audiences, key="examples_audience")
    for guide in WORKFLOW_GUIDES:
        if audience != "Explore all workflows" and audience != guide.audience:
            continue
        with st.container(border=True):
            st.subheader(guide.title)
            st.caption(f"{guide.audience} · {guide.dimensions} · Written guide")
            st.write(guide.outcome)
            st.link_button("Read workflow", f"{DOCS_BASE_URL}/workflows/training/{guide.slug}.html")
            st.caption(f"Example pack: `bfs examples prepare bfs-examples --recipe {guide.slug}`")

    st.caption(
        "Using your own data: check channel roles, voxel sizes, crop bounds and model paths before processing. "
        "Opening a guide leaves your project and saved parameters in place."
    )
