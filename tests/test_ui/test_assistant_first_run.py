"""First-attempt evals: from a fresh BFS2 (no project folder, registry defaults), the assistant's tool
path with only goal-level choices must give settings that pass the preflight AND that ``bfs batch``
runs without a missing-setting error.

Each case starts where a new user starts: BFS2's default project folder holding the registry
defaults. It then does what the router prompt tells Claude to do (bfs_set_project, propose only the
goal, bfs_check_setup) and runs the real stage entry points in process. Only the heavy compute is
replaced: Cellpose (a threshold-and-label fake that still reads the channel the stage picked) and,
for label-free, the network that predicts the virtual channels. Preprocessing, the parameter
adapters, every start-of-stage check and tracking run for real on a tiny synthetic stack.
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mcp")
tifffile = pytest.importorskip("tifffile")

from bfs2.config.params_io import ensure_default_params, load_params_csv
from bfs2.recipes import recipe_differences
from bfs2.ui.assistant.project import default_project_root
from bfs2.ui.assistant.session import AssistantSession
from bfs2.ui.assistant.tools import AssistantTools, ParamChange
from bfs2.ui.streamlit_app import background_jobs

# Not no_host_probes: bfs batch itself records the git commit in its run manifest, as in production.
pytestmark = pytest.mark.integration

LATTICE_LIVE = Path("/mnt/d/BFS_tracking_figure/paper_params/training/lattice_training_anchored.csv")
LATTICE_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "lattice_training_processing.csv"


def _stack(folder: Path) -> Path:
    """Two channels (BF, H2B), two timepoints, two bright nuclei in H2B; 0.5 x 0.5 x 1.0 um voxels."""
    folder.mkdir(parents=True)
    t, c, z, y, x = 2, 2, 5, 32, 32
    data = np.full((t, c, z, y, x), 120, np.uint16)
    zz, yy, xx = np.ogrid[:z, :y, :x]
    for ti in range(t):
        for cy, cx in ((9 + ti, 9), (22, 22 - ti)):
            data[ti, 1][((zz - 2) ** 2 * 4 + (yy - cy) ** 2 + (xx - cx) ** 2) < 20] = 3000
    image = folder / "embryo.ome.tif"
    tifffile.imwrite(
        image,
        data,
        ome=True,
        metadata={
            "axes": "TCZYX",
            "PhysicalSizeX": 0.5,
            "PhysicalSizeY": 0.5,
            "PhysicalSizeZ": 1.0,
            "Channel": {"Name": ["BF", "H2B"]},
        },
    )
    return image


@pytest.fixture
def fresh_bfs(tmp_path, monkeypatch):
    """A just-started BFS2: the default project folder with the registry defaults, nothing chosen."""
    from bfs2.ui.streamlit_app import state

    (tmp_path / "install").mkdir()
    monkeypatch.chdir(tmp_path / "install")  # BFS2's working directory: its default project lives here
    monkeypatch.setattr(state, "_LAST_PROJECT_FILE", tmp_path / "install" / ".last_project_root")
    root = default_project_root()
    csv = root / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)  # what init_params writes on the first render
    tools = AssistantTools(AssistantSession(root, csv), request_id=lambda: "eval")
    tools.session.set_run_mode("background")  # the evals run bfs_run_pipeline's headless path
    yield tools
    with background_jobs._registry_lock:
        for key in [k for k in background_jobs._registry if str(tmp_path) in k]:
            del background_jobs._registry[key]


@pytest.fixture
def fake_compute(monkeypatch):
    """Replace Cellpose with a threshold-and-label fake; record what segmentation was asked to read."""
    import bfs2.cli as cli
    from bfs2.segmentation import orchestrator

    calls: list[Any] = []

    def segment(request, gpu_scheduler=None, model_cache=None):
        from scipy import ndimage

        calls.append(request)
        source = Path(request.nuclei_input_override)
        image = tifffile.imread(source)
        labels, count = ndimage.label(image > image.mean() + image.std())
        request.output_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(request.output_dir / f"{source.stem}_cp_masks.tif", labels.astype(np.uint16))
        return SimpleNamespace(success=True, num_objects=int(count), error_message=None)

    monkeypatch.setattr(orchestrator, "preload_segmentation_models", lambda **_: ({}, {}))
    monkeypatch.setattr(cli, "run_segmentation", segment)
    yield calls
    cli._SEG_RUNTIME_CACHE.clear()


def _first_attempt(tools: AssistantTools, image: Path, goal: dict[str, Any], stages: list[str]) -> dict[str, Any]:
    """The router prompt's "from a default state" procedure, then the stages, in process."""
    from bfs2.cli import BFS2CLI

    status = tools.bfs_status()
    assert status["project_is_default"], status
    refused = tools.bfs_run_pipeline(stages)
    assert not refused["ok"] and "bfs_set_project" in refused["error"]

    moved = tools.bfs_set_project(data_path=str(image))
    assert moved["ok"] and moved["status"] == "created", moved
    assert Path(moved["project_root"]) == image.parent.parent / f"{image.parent.name}_BFS"

    proposed = tools.bfs_propose_params(
        [ParamChange(name=k, value=v, reason="The user's goal.", evidence="user") for k, v in goal.items()]
    )
    assert proposed["ok"], proposed
    check = tools.bfs_check_setup(stages)
    assert check["ready"], check
    assert tools.preflight_gate(stages) is None

    dataset = tools._dataset_csv(name="eval")
    code = BFS2CLI().batch(
        str(tools.session.params_csv),
        str(dataset),
        stages=",".join(stages),
        output_dir=str(tools.project_root),
        gpu=False,
    )
    assert code == 0, "bfs batch failed on the first attempt"
    return {"check": check, "proposed": proposed, "params": load_params_csv(tools.session.params_csv)}


def test_nuclei_segmentation_and_tracking_run_on_the_first_attempt(fresh_bfs, fake_compute, tmp_path):
    """(a) Before: 'Raw Denoised' with denoise off, then 'Pixel sampling is undefined' in tracking.

    The registry default is now auto (#815), which reads the folder the enabled preprocessing writes, so
    the source needs no fix: the preflight must resolve auto the way bfs batch does, not read it as a folder.
    """
    image = _stack(tmp_path / "data" / "embryo1")
    outcome = _first_attempt(
        fresh_bfs, image, {"raw": str(image), "nuclei_channel_index": 1}, ["preprocess", "segment", "track"]
    )
    applied = {f["name"] for f in outcome["check"]["applied_fixes"]}
    assert "raw" in applied and "seg_nuclei_input_source" not in applied
    assert outcome["params"]["seg_nuclei_input_source"] == "auto"
    assert {d["name"] for d in outcome["proposed"]["derived"]} >= {"channel_count", "voxel_xy_um", "anisotropy_ratio"}
    assert [Path(r.nuclei_input_override).name for r in fake_compute] == [
        "embryo1_S0_C1_T0001.tif",
        "embryo1_S0_C1_T0002.tif",
    ]
    assert list(fresh_bfs.project_root.rglob("tracking_data.json"))


def test_label_free_then_segmentation_on_the_virtual_nuclei_run_on_the_first_attempt(
    fresh_bfs, fake_compute, tmp_path, monkeypatch
):
    """(b) The real-session failure: 'Missing required ... lf_nuclei_channel_index' after label-free ran."""
    import bfs2.cli as cli

    image = _stack(tmp_path / "data" / "embryo2")
    models = tmp_path / "install" / "models" / "labelfree"
    (models / "nuclei").mkdir(parents=True)  # the install's models: found by the GUI, not by bfs batch
    real = cli.run_preprocessing

    def predict(request, progress_callback=None):
        """Real preprocessing, then the network's output: the H2B stack written as C<channel_count>."""
        result = real(dataclasses.replace(request, label_free_enabled=False), progress_callback=progress_callback)
        raw = Path(request.output_dir) / "preprocessed" / "Raw"
        for source in raw.rglob("*_C1_T*.tif"):
            target = Path(request.output_dir) / "preprocessed" / "LabelFree" / source.parent.name
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, target / source.name.replace("_C1_", "_C2_"))
        return result

    monkeypatch.setattr(cli, "run_preprocessing", predict)
    outcome = _first_attempt(
        fresh_bfs,
        image,
        {"raw": str(image), "label_free_enabled": True, "seg_nuclei_input_source": "Label-Free"},
        ["preprocess", "segment"],
    )
    params = outcome["params"]
    assert (params["lf_nuclei_channel_index"], params["lf_cell_channel_index"]) == ("2", "3")
    assert params["label_free_model_dir"] == str(models)
    assert [Path(r.nuclei_input_override).parent.parent.name for r in fake_compute] == ["LabelFree", "LabelFree"]
    assert all("_C2_" in Path(r.nuclei_input_override).name for r in fake_compute)


def test_structure_segmentation_on_a_named_channel_runs_on_the_first_attempt(
    fresh_bfs, fake_compute, tmp_path, monkeypatch
):
    """(c) Nellie structure segmentation on the channel the user named (bfs batch skips it, silently, when
    its input folder or channel does not resolve)."""
    from bfs2.segmentation import structure_segmentation

    structure_calls: list[dict[str, Any]] = []

    def nellie(**kwargs):
        structure_calls.append(kwargs)
        return {"processed": len(kwargs["channels"]), "failed": 0}

    monkeypatch.setattr(structure_segmentation, "run_structure_segmentation_batch", nellie)
    image = _stack(tmp_path / "data" / "embryo3")
    _first_attempt(
        fresh_bfs,
        image,
        {"raw": str(image), "nuclei_channel_index": 1, "seg_structure_enable": True, "seg_structure_channels": "H2B"},
        ["preprocess", "segment"],
    )
    ((call,),) = [structure_calls]
    assert call["method"] == "nellie" and call["channels"] == [1]
    assert call["structure_input_dir"] == fresh_bfs.project_root / "preprocessed" / "Raw" / "embryo3_S0"


@pytest.mark.parametrize("source", [LATTICE_LIVE, LATTICE_FIXTURE], ids=["paper-params", "vendored"])
def test_the_lattice_workflow_settings_run_on_the_first_attempt(fresh_bfs, fake_compute, tmp_path, monkeypatch, source):
    """(d) The lattice training settings applied as a recipe (processing settings only), then the goal.

    The paper's pinned CSV when this machine has it; otherwise its processing rows, vendored.
    """
    import bfs2.cli as cli
    from bfs2.config.preflight import planned_preprocess_outputs

    if not source.is_file():
        pytest.skip(f"{source} is not on this machine")
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    lattice = dict(zip(frame["Parameter"], frame["Value"], strict=True))
    image = _stack(tmp_path / "data" / "lattice")

    def preprocess(request, progress_callback=None):
        """The chain's folders, written by plain extraction (CP3 denoise and the crop need a GPU env)."""
        plain = dataclasses.replace(
            request, denoise=False, z_attenuation=False, crop_enabled=False, black_reference=False
        )
        result = cli_preprocess(plain, progress_callback=progress_callback)
        raw = Path(request.output_dir) / "preprocessed" / "Raw"
        params = load_params_csv(fresh_bfs.session.params_csv)
        for planned in planned_preprocess_outputs(params):
            target = Path(request.output_dir) / planned.folder
            if target != raw:
                shutil.copytree(raw, target, dirs_exist_ok=True)
        return result

    cli_preprocess = cli.run_preprocessing
    monkeypatch.setattr(cli, "run_preprocessing", preprocess)
    # The workstation's install carries the Cellpose 3 environment denoise runs in (.venv-cp3).
    from bfs2.preprocessing import denoise

    install = Path.cwd()
    (install / ".venv-cp3" / "bin").mkdir(parents=True)
    (install / ".venv-cp3" / "bin" / "python").write_bytes(b"")  # found, never run: the fake skips denoise
    monkeypatch.setattr(denoise, "_find_bfs_root_candidates", lambda: [install])
    current = fresh_bfs.session.current_params()
    recipe = {name: value for name, (value, _now) in recipe_differences(lattice, current).items()}
    # bfs_apply_recipe's path: the recipe's processing settings, then the goal on top.
    fresh_bfs.session.propose(
        [
            {"name": k, "stage": "segment", "value": v, "reason": "lattice recipe", "evidence": str(source)}
            for k, v in recipe.items()
        ],
        request_id="eval",
    )
    _first_attempt(fresh_bfs, image, {"raw": str(image), "nuclei_channel_index": 1}, ["preprocess", "segment"])
    assert fake_compute and all("_C1_" in Path(r.nuclei_input_override).name for r in fake_compute)
    assert {r.model_nuc for r in fake_compute} == {lattice["seg_model_nuc"]}
