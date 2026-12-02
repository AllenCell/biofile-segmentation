"""The bead switch: "this dataset contains fiducial beads" is enough on its own.

The bead filter reads the intensity volumes the masks were segmented from. It used to need
``track_bead_image_folder`` typed in by hand and silently skipped without it -- while
still paying for a second tracking pass. It must never read the Load Data ``bead_path``,
which is the channel-alignment bead STACK, a different acquisition altogether.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from bfs2.adapters.params_adapter import params_to_tracking_request
from bfs2.config._default_params import DEFAULT_PARAMS

N_FRAMES = 12
SHAPE = (6, 32, 32)
NUCLEUS, BEAD = 1, 2


def _project(root: Path) -> Path:
    """A BFS project: preprocessed/<P>/<scene>/ volumes, segmented/<P>_3d_flows/<scene>/ masks.

    One nucleus drifts a pixel per frame and is dim; one bead sits still and saturates.
    Both are small, long-lived and slow, so only brightness tells them apart -- which is
    exactly what the bead filter must read from the RIGHT images.
    """
    import tifffile

    scene = "plate_P0"
    images = root / "preprocessed" / "Denoised" / scene
    masks = root / "segmented" / "Denoised_3d_flows" / scene
    images.mkdir(parents=True)
    masks.mkdir(parents=True)
    for t in range(N_FRAMES):
        labels = np.zeros(SHAPE, np.uint16)
        labels[1:5, 4:12, 4 + t // 4 : 12 + t // 4] = NUCLEUS
        labels[2:4, 22:25, 22:25] = BEAD
        image = np.full(SHAPE, 200, np.uint16)
        image[labels == NUCLEUS] = 1000
        image[labels == BEAD] = 60000
        tifffile.imwrite(masks / f"{scene}_C1_T{t:03d}_cp_masks.tif", labels)
        tifffile.imwrite(images / f"{scene}_C1_T{t:03d}.tif", image)
    return root / "segmented" / "Denoised_3d_flows"


def _decoy_bead_stack(root: Path) -> Path:
    """A Load Data bead stack: saturated everywhere. Read by mistake, it makes the
    nucleus bead-like too, and the nucleus is deleted."""
    import tifffile

    folder = root / "bead_stack"
    folder.mkdir()
    for t in range(N_FRAMES):
        tifffile.imwrite(folder / f"plate_P0_C1_T{t:03d}.tif", np.full(SHAPE, 65000, np.uint16))
    return folder


def _labels_tracked(out: Path) -> set[int]:
    data = json.loads(next(out.rglob("tracking_data.json")).read_text())
    return {int(d["label_id"]) for dets in data["tracks"].values() for d in dets}


def _params(**rows: str) -> dict[str, str]:
    params = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}
    params.update(
        {
            "voxel_xy_um": "1.0",
            "voxel_z_um": "1.0",
            "track_use_gpu": "False",
            "track_export_geff": "False",
            "track_bead_keep_fiducials": "0",
        }
    )
    params.update(rows)
    return params


@pytest.mark.integration
def test_the_bead_switch_alone_removes_the_bead_and_never_reads_the_alignment_bead_stack(tmp_path):
    """Switch on + a threshold: no bead folder, a Load Data bead_path pointing at a decoy."""
    from bfs2.api import run_tracking

    masks_dir = _project(tmp_path / "project")
    control = tmp_path / "control"
    assert run_tracking(params_to_tracking_request(_params(), masks_dir, control)).success
    assert _labels_tracked(control) == {NUCLEUS, BEAD}, "without the switch the bead is a track"

    params = _params(
        track_bead_filter="True",
        track_bead_min_intensity="50000",
        bead_path=str(_decoy_bead_stack(tmp_path)),
    )
    out = tmp_path / "tracked"

    result = run_tracking(params_to_tracking_request(params, masks_dir, out))

    assert result.success, result.error_message
    assert _labels_tracked(out) == {NUCLEUS}, "the bead stays, or the nucleus was judged on the bead stack"


@pytest.mark.integration
def test_a_switch_that_cannot_run_says_what_is_missing_and_costs_no_second_pass(tmp_path, monkeypatch, caplog):
    """No threshold: one pass, the bead stays, and the reason reaches the log and the UI."""
    import bfs2.api as api

    masks_dir = _project(tmp_path / "project")
    out = tmp_path / "tracked"
    passes: list[int] = []
    from bfs2.tracking import orchestrator

    # run_tracking imports the orchestrator's function at call time, so this counts every pass.
    original = orchestrator.process_position_group

    def counting(*args, **kwargs):
        passes.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(orchestrator, "process_position_group", counting)
    messages: list[str] = []

    with caplog.at_level(logging.WARNING):
        result = api.run_tracking(
            params_to_tracking_request(_params(track_bead_filter="True"), masks_dir, out),
            output_callback=messages.append,
        )

    assert result.success, result.error_message
    assert len(passes) == 1, "a filter that cannot act must not cost a second tracking pass"
    assert _labels_tracked(out) == {NUCLEUS, BEAD}
    notice = [m for m in messages if "track_bead_filter is on but cannot run" in m]
    assert notice and "track_bead_min_intensity" in notice[0], messages


@pytest.mark.unit
def test_the_bead_folder_resolves_explicit_then_intensity_then_the_projects_own(tmp_path):
    from bfs2.tracking.file_utils import resolve_bead_image_folder

    masks_dir = _project(tmp_path / "project")
    own = tmp_path / "project" / "preprocessed" / "Denoised"
    explicit = tmp_path / "explicit"
    intensity = tmp_path / "intensity"
    explicit.mkdir()
    intensity.mkdir()

    assert resolve_bead_image_folder(str(explicit), str(intensity), masks_dir) == (explicit, "track_bead_image_folder")
    assert resolve_bead_image_folder("", str(intensity), masks_dir) == (intensity, "track_intensity_image_folder")
    assert resolve_bead_image_folder("", "", masks_dir)[0] == own


@pytest.mark.unit
def test_a_named_bead_folder_that_is_missing_is_a_problem_not_a_guess(tmp_path):
    from bfs2.tracking.file_utils import resolve_bead_image_folder

    masks_dir = _project(tmp_path / "project")

    folder, problem = resolve_bead_image_folder(str(tmp_path / "gone"), "", masks_dir)

    assert folder is None
    assert "track_bead_image_folder" in problem and "not a readable directory" in problem


@pytest.mark.unit
def test_masks_outside_a_project_with_no_folder_named_explain_themselves(tmp_path):
    from bfs2.tracking.file_utils import resolve_bead_image_folder

    folder, problem = resolve_bead_image_folder("", "", tmp_path / "loose_masks")

    assert folder is None
    assert "track_intensity_image_folder" in problem


@pytest.mark.unit
def test_volumes_are_listed_from_scene_folders_when_the_folder_holds_none_itself(tmp_path):
    from bfs2.tracking.file_utils import intensity_volumes_in

    _project(tmp_path / "project")
    own = tmp_path / "project" / "preprocessed" / "Denoised"

    assert len(intensity_volumes_in(own)) == N_FRAMES
    assert len(intensity_volumes_in(own / "plate_P0")) == N_FRAMES
    assert intensity_volumes_in(tmp_path / "project" / "segmented") == []  # masks are never volumes


@pytest.mark.integration
def test_the_processing_log_records_the_bead_filter_the_run_actually_used(tmp_path, monkeypatch):
    """A filter turned off by the preflight must not be logged as on."""
    import bfs2.api as api

    masks_dir = _project(tmp_path / "project")
    logged: list[bool] = []
    monkeypatch.setattr(api, "_write_processing_log", lambda request, stage: logged.append(request.bead_filter))

    result = api.run_tracking(
        params_to_tracking_request(_params(track_bead_filter="True"), masks_dir, tmp_path / "tracked")
    )

    assert result.success, result.error_message
    assert logged == [False]


@pytest.mark.integration
def test_a_bead_folder_with_no_volumes_costs_no_second_pass(tmp_path, monkeypatch):
    """A folder that exists but holds no intensity volumes cannot feed the filter either."""
    from bfs2.api import run_tracking
    from bfs2.tracking import orchestrator

    masks_dir = _project(tmp_path / "project")
    empty = tmp_path / "empty_images"
    empty.mkdir()
    passes: list[int] = []
    original = orchestrator.process_position_group

    def counting(*args, **kwargs):
        passes.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(orchestrator, "process_position_group", counting)
    messages: list[str] = []
    params = _params(track_bead_filter="True", track_bead_min_intensity="50000", track_bead_image_folder=str(empty))

    result = run_tracking(
        params_to_tracking_request(params, masks_dir, tmp_path / "tracked"), output_callback=messages.append
    )

    assert result.success, result.error_message
    assert len(passes) == 1
    notice = [m for m in messages if "track_bead_filter is on but cannot run" in m]
    assert notice and "no intensity volumes" in notice[0], messages


@pytest.mark.integration
def test_a_preflight_that_raises_fails_the_run_instead_of_escaping_it(tmp_path, monkeypatch):
    """The preflight sits inside run_tracking's error boundary: a failure is a failed result."""
    import bfs2.api as api

    masks_dir = _project(tmp_path / "project")

    def boom(request):
        raise OSError("share went away")

    monkeypatch.setattr(api, "bead_filter_problem", boom)
    params = _params(track_bead_filter="True", track_bead_min_intensity="50000")

    result = api.run_tracking(params_to_tracking_request(params, masks_dir, tmp_path / "tracked"))

    assert result.success is False
    assert "share went away" in result.error_message


@pytest.mark.integration
def test_a_mitotic_resplit_that_cannot_run_costs_no_second_pass(tmp_path, monkeypatch):
    """The mitotic gate is checked before pass 1 like the bead switch: off, with the reason named."""
    import bfs2.api as api
    from bfs2.tracking import orchestrator

    masks_dir = _project(tmp_path / "project")
    out = tmp_path / "tracked"
    passes: list[int] = []
    original = orchestrator.process_position_group

    def counting(*args, **kwargs):
        passes.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(orchestrator, "process_position_group", counting)
    monkeypatch.setattr(api, "mitotic_resplit_problem", lambda request: "no intensity volumes resolve")
    messages: list[str] = []
    result = api.run_tracking(
        params_to_tracking_request(_params(track_mitotic_resplit="True"), masks_dir, out),
        output_callback=messages.append,
    )

    assert result.success, result.error_message
    assert len(passes) == 1, "a mitotic gate that cannot act must not cost a second tracking pass"
    assert any("track_mitotic_resplit is on but cannot run: no intensity volumes resolve" in m for m in messages), (
        messages
    )
