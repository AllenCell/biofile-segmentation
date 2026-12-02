"""The assistant's setup tools: choosing the project folder, derived settings, the preflight and its gate."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from bfs2.config.params_io import ensure_default_params, load_params_csv, update_params_in_csv
from bfs2.ui.assistant import tools as tools_mod
from bfs2.ui.assistant.project import PARAMS_RELPATH
from bfs2.ui.assistant.session import AssistantSession
from bfs2.ui.assistant.tools import AssistantTools, ParamChange
from bfs2.ui.streamlit_app import background_jobs

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_host_probes")]

META = SimpleNamespace(
    channel_names=["BF", "H2B"],
    n_channels=2,
    n_timepoints=3,
    voxel_size_x_um=0.2,
    voxel_size_y_um=0.2,
    voxel_size_z_um=0.5,
    time_interval_ms=None,
)


@pytest.fixture
def default_tools(tmp_path, monkeypatch):
    """Tools in BFS2's default project folder (no project chosen); the last-project file is a temp file."""
    from bfs2.ui import assistant
    from bfs2.ui.streamlit_app import state

    install = tmp_path / "install"
    install.mkdir()
    monkeypatch.chdir(install)
    monkeypatch.setattr(state, "_LAST_PROJECT_FILE", install / ".last_project_root")
    monkeypatch.setattr(assistant, "_routers", {})
    monkeypatch.setattr(assistant, "_moved", {})
    csv = install / "project" / PARAMS_RELPATH
    ensure_default_params(csv)
    yield AssistantTools(AssistantSession(install / "project", csv), request_id=lambda: "req")
    with background_jobs._registry_lock:
        for key in [k for k in background_jobs._registry if str(tmp_path) in k]:
            del background_jobs._registry[key]


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "data" / "exp1.nd2"
    path.parent.mkdir()
    path.write_bytes(b"x")
    return path


@pytest.fixture
def metadata(monkeypatch):
    from bfs2.io import metadata_extractor

    reads: list[str] = []

    def extract(path, **_):
        reads.append(str(path))
        return META

    monkeypatch.setattr(metadata_extractor, "extract_metadata", extract)
    return reads


def _change(name, value):
    return ParamChange(name=name, value=value, reason="The user's goal.", evidence="user")


# ---------------------------------------------------------------- project folder
def test_status_says_when_no_project_folder_is_chosen(default_tools):
    status = default_tools.bfs_status()
    assert status["project_is_default"] and "bfs_set_project" in status["note"]


def test_set_project_creates_a_folder_next_to_the_data_and_moves_everything(default_tools, image, tmp_path):
    from bfs2.ui import assistant
    from bfs2.ui.streamlit_app import state

    default_tools.bfs_propose_params([_change("raw", str(image)), _change("nuclei_channel_index", 1)])
    old_root = default_tools.project_root
    assistant._routers[str(old_root.resolve())] = SimpleNamespace(session=default_tools.session)

    out = default_tools.bfs_set_project()
    target = tmp_path / "data" / "exp1_BFS"
    assert out == {
        "ok": True,
        "project_root": str(target),
        "status": "created",
        "created": True,
        "params_csv": str(target / PARAMS_RELPATH),
        "settings": "carried over from the scratch folder",
        "why": f"next to the input data ({image}), named after it",
        "previous": str(old_root),
        "note": "The user's BFS2 tab opens this folder on its next refresh. Tell the user the folder and why.",
    }
    assert default_tools.project_root == target and default_tools.session.params_csv == target / PARAMS_RELPATH
    params = load_params_csv(target / PARAMS_RELPATH)
    assert (params["project_root"], params["raw"], params["nuclei_channel_index"]) == (str(target), str(image), "1")
    assert assistant.moved_project(old_root) == str(target)  # open BFS tabs follow it once
    assert state._LAST_PROJECT_FILE.read_text() == str(target)
    assert assistant._routers[str(target.resolve())].session is default_tools.session
    assert not default_tools.bfs_status()["project_is_default"]
    assert default_tools.bfs_set_project(project_root=str(target))["status"] == "already the project folder"


def test_set_project_never_takes_another_project_without_asking(default_tools, image, tmp_path):
    update_params_in_csv(default_tools.session.params_csv, {"raw": str(image)})
    other = tmp_path / "other"
    ensure_default_params(other / PARAMS_RELPATH)
    update_params_in_csv(other / PARAMS_RELPATH, {"raw": "D:/elsewhere.nd2", "seg_nuclei_min_size": "5"})
    refused = default_tools.bfs_set_project(project_root=str(other))
    assert not refused["ok"] and refused["needs_choice"] and "is the project for D:/elsewhere.nd2" in refused["folder"]
    assert default_tools.project_root == tmp_path / "install" / "project"
    # reuse_existing is no answer to which settings win: the user still has to choose.
    assert default_tools.bfs_set_project(project_root=str(other), reuse_existing=True)["needs_choice"]

    earlier = other / ".bfs_assistant" / "state.json"
    earlier.parent.mkdir()
    earlier.write_text('{"requests": ["its own conversation"]}', encoding="utf-8")
    reused = default_tools.bfs_set_project(project_root=str(other), on_existing="keep")
    assert reused["status"].startswith("opened existing")
    assert load_params_csv(other / PARAMS_RELPATH)["seg_nuclei_min_size"] == "5"  # its own settings stay
    # Its earlier assistant state is saved over by this conversation, so a copy is kept first.
    (backup,) = earlier.parent.glob("state.*.json.bak")
    assert backup.read_text(encoding="utf-8") == '{"requests": ["its own conversation"]}'
    assert str(backup) in reused["status"]


def test_set_project_into_a_folder_of_other_files_creates_its_settings_when_allowed(default_tools, tmp_path):
    folder = tmp_path / "shared"
    folder.mkdir()
    (folder / "readme.txt").write_text("x")
    assert not default_tools.bfs_set_project(project_root=str(folder))["ok"]
    assert default_tools.bfs_set_project(project_root=str(folder), reuse_existing=True)["status"] == "opened existing"
    assert not list(folder.rglob("*.json.bak"))  # nothing to keep aside
    assert (folder / PARAMS_RELPATH).is_file()


def test_set_project_needs_an_input_or_an_absolute_path(default_tools):
    assert "No input yet" in default_tools.bfs_set_project()["error"]
    assert "not an absolute path" in default_tools.bfs_set_project(project_root="relative/folder")["error"]


def test_set_project_waits_for_running_work(default_tools, image, monkeypatch):
    busy = SimpleNamespace(stage="assistant_run", is_active=True)
    monkeypatch.setattr(tools_mod, "jobs_for_project", lambda _root: [busy])
    out = default_tools.bfs_set_project(data_path=str(image))
    assert not out["ok"] and "still running" in out["error"]


# ---------------------------------------------------------------- derived settings
def test_propose_adds_what_the_gui_would_derive_and_reports_it(default_tools, image, metadata):
    out = default_tools.bfs_propose_params(
        [
            _change("raw", str(image)),
            _change("label_free_enabled", True),
            _change("seg_nuclei_input_source", "Label-Free"),
        ]
    )
    derived = {d["name"]: d["value"] for d in out["derived"]}
    assert derived["channel_count"] == "2" and derived["lf_nuclei_channel_index"] == "2"
    assert derived["voxel_xy_um"] == "0.2" and float(derived["anisotropy_ratio"]) == pytest.approx(2.5)
    assert not any(name.endswith("_from_file") for name in derived)  # bookkeeping, saved but not explained
    params = load_params_csv(default_tools.session.params_csv)
    assert params["voxel_xy_um_from_file"] == "0.2" and params["lf_cell_channel_index"] == "3"
    # The metadata is read once per input.
    default_tools.bfs_propose_params([_change("seg_nuclei_min_size", 10)])
    assert metadata == [str(image)]


def test_an_explicit_value_wins_over_a_derived_one(default_tools, image, metadata):
    out = default_tools.bfs_propose_params([_change("raw", str(image)), _change("channel_count", 3)])
    assert "channel_count" not in {d["name"] for d in out["derived"]}
    assert load_params_csv(default_tools.session.params_csv)["channel_count"] == "3"


def test_unreadable_metadata_skips_those_rules_and_says_so(default_tools, image, monkeypatch):
    from bfs2.io import metadata_extractor

    def broken(*_args, **_kwargs):
        raise OSError("cannot read")

    monkeypatch.setattr(metadata_extractor, "extract_metadata", broken)
    out = default_tools.bfs_propose_params([_change("raw", str(image))])
    assert "derived" not in out and "Could not read the metadata" in out["metadata_note"]


# ---------------------------------------------------------------- preflight and its gate
def test_check_setup_applies_the_fixes_it_can_derive_and_reports_what_is_left(default_tools, image, metadata):
    # A source no enabled step writes (the old registry default, before auto).
    update_params_in_csv(
        default_tools.session.params_csv,
        {"raw": str(image), "nuclei_channel_index": "1", "seg_nuclei_input_source": "Raw Denoised"},
    )
    out = default_tools.bfs_check_setup(["preprocess", "segment", "track"])
    assert out["ok"] and out["ready"], out
    assert {f["name"] for f in out["applied_fixes"]} >= {"seg_nuclei_input_source", "voxel_xy_um", "anisotropy_ratio"}
    assert out["applied_status"] == "applied"
    assert [p["stage"] for p in out["chain"]] == ["preprocess", "segment", "track"]
    assert load_params_csv(default_tools.session.params_csv)["seg_nuclei_input_source"] == "Raw (no preprocessing)"


def test_check_setup_without_applying_leaves_the_settings_and_lists_the_fixes(default_tools, image, metadata):
    update_params_in_csv(
        default_tools.session.params_csv,
        {"raw": str(image), "nuclei_channel_index": "1", "seg_nuclei_input_source": "Raw Denoised"},
    )
    out = default_tools.bfs_check_setup(["preprocess", "segment"], apply_fixes=False)
    assert not out["ready"] and "applied_fixes" not in out
    assert "seg_nuclei_input_source" in {f["key"] for f in out["fixes"]}
    default_tools.session.set_auto_apply(False)
    waiting = default_tools.bfs_check_setup(["preprocess", "segment"])
    assert waiting["applied_status"] == "awaiting user approval on the Home page" and not waiting["ready"]


def test_check_setup_defaults_to_the_pipeline_pages_stages(default_tools):
    assert default_tools._enabled_stages() == ["preprocess", "segment", "features", "track"]
    update_params_in_csv(
        default_tools.session.params_csv,
        {f"pipeline_run_{s}": "False" for s in ("preprocess", "segment", "features", "track")},
    )
    assert default_tools._enabled_stages() == ["preprocess", "segment"]


def test_the_gate_refuses_in_the_default_folder_and_on_a_failing_preflight(default_tools, image, metadata, tmp_path):
    refused = default_tools.preflight_gate(["preprocess"])
    assert refused is not None and "bfs_set_project" in refused["error"]
    update_params_in_csv(default_tools.session.params_csv, {"raw": str(image)})
    default_tools.bfs_set_project()
    default_tools.session.set_run_mode("background")  # bfs_run_pipeline is Claude's own background run
    out = default_tools.bfs_run_pipeline(["segment"], timepoints="1-1", wait_seconds=0)
    assert not out["ok"] and not out["ready"] and "Not started" in out["error"]
    assert any("nuclei" in e["message"] for e in out["errors"])
    assert background_jobs.get_job(tools_mod.JOB_STAGES["run"], default_tools.project_root) is None
    update_params_in_csv(default_tools.session.params_csv, {"nuclei_channel_index": "1"})
    default_tools.bfs_check_setup(["preprocess", "segment"])
    assert default_tools.preflight_gate(["preprocess", "segment"]) is None


def test_tuning_tools_never_write_into_the_default_folder(default_tools, image):
    """bfs_tune_grid / bfs_optimize_preprocessing write under <project>/tuning: not BFS2's default folder."""
    update_params_in_csv(default_tools.session.params_csv, {"raw": str(image)})
    for out in (
        default_tools.bfs_tune_grid("seg_nuclei_min_size=10,20", wait_seconds=0),
        default_tools.bfs_optimize_preprocessing(wait_seconds=0),
    ):
        assert not out["ok"] and "bfs_set_project" in out["error"], out
    assert not (default_tools.project_root / "tuning").exists()
    assert not list(default_tools.session.state_dir.glob("dataset_*.csv"))


def test_list_params_says_when_a_setting_is_derived_or_required(default_tools):
    rows = {
        r["name"]: r
        for r in default_tools.bfs_list_params(names=["lf_nuclei_channel_index", "seg_nuclei_min_size"])["params"]
    }
    assert "channel_count" in rows["lf_nuclei_channel_index"]["depends"]
    assert "depends" not in rows["seg_nuclei_min_size"]


# ---------------------------------------------------------------- tracking profile
def _ome_tiff(path: Path, *, lattice: bool) -> Path:
    """A one-plane OME-TIFF whose OME-XML names the instrument the way a stitched lattice export does."""
    import numpy as np

    tifffile = pytest.importorskip("tifffile")
    instrument = (
        '<Instrument ID="Instrument:0"><Microscope Model="Lattice Lightsheet"/></Instrument>' if lattice else ""
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">{instrument}'
        '<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="4" SizeY="4" '
        'SizeZ="1" SizeC="1" SizeT="1"><Channel ID="Channel:0:0" SamplesPerPixel="1"/>'
        '<TiffData IFD="0" PlaneCount="1"/></Pixels></Image></OME>'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.zeros((4, 4), np.uint16), description=xml)
    return path


@pytest.fixture
def navigated(default_tools, monkeypatch):
    """The pages Claude asks the BFS tab to open, in order."""
    pages: list[str] = []
    real = default_tools.session.request_navigation

    def record(page, tab=None):
        pages.append(page)
        real(page, tab)

    monkeypatch.setattr(default_tools.session, "request_navigation", record)
    return pages


def test_lattice_data_gets_the_tracking_profile_when_its_input_is_proposed(
    default_tools, metadata, navigated, tmp_path
):
    image = _ome_tiff(tmp_path / "data" / "lattice" / "stitched_TP1.ome.tif", lattice=True)
    out = default_tools.bfs_propose_params([_change("raw", str(image))])
    profile = out["tracking_profile"]
    assert profile["profile"] == "lattice" and "Lattice Lightsheet" in profile["reason"]
    assert {"track_search_radius_um", "track_max_gap", "track_fragment_rejoin"} <= set(profile["settings"])
    assert "fiducial beads" in profile["note"] and profile["kept"] == {}
    params = load_params_csv(default_tools.session.params_csv)
    assert params["track_profile"] == "lattice" and float(params["track_search_radius_um"]) == 9.5
    assert params["track_max_gap"] == "6" and params["track_bead_filter"].lower() == "false"
    assert "tracking" in navigated, "the Track page opens before its settings change"
    # Applied once: the project now names its profile, so a later change leaves tracking alone.
    again = default_tools.bfs_propose_params([_change("seg_nuclei_min_size", 10)])
    assert "tracking_profile" not in again


def test_check_setup_applies_the_lattice_profile_and_keeps_what_the_user_set(default_tools, metadata, tmp_path):
    image = _ome_tiff(tmp_path / "data" / "lattice" / "stitched_TP1.ome.tif", lattice=True)
    update_params_in_csv(
        default_tools.session.params_csv, {"raw": str(image), "nuclei_channel_index": "0", "track_max_gap": "4"}
    )
    out = default_tools.bfs_check_setup(["preprocess", "segment", "track"])
    profile = out["tracking_profile"]
    assert profile["status"] == "applied" and profile["kept"] == {"track_max_gap": "4"}
    assert "track_max_gap" not in profile["settings"]
    assert not any(f["name"].startswith("track_") for f in out.get("applied_fixes", []))
    params = load_params_csv(default_tools.session.params_csv)
    assert params["track_max_gap"] == "4", "a value the user set is never overwritten"
    assert params["track_profile"] == "lattice" and params["track_min_length"] == "3"


def test_check_setup_without_applying_only_reports_the_profile(default_tools, metadata, tmp_path):
    image = _ome_tiff(tmp_path / "data" / "lattice" / "stitched_TP1.ome.tif", lattice=True)
    update_params_in_csv(default_tools.session.params_csv, {"raw": str(image)})
    out = default_tools.bfs_check_setup(["track"], apply_fixes=False)
    assert out["tracking_profile"]["status"].startswith("not applied")
    assert load_params_csv(default_tools.session.params_csv)["track_profile"] == "auto"


def test_data_from_another_microscope_keeps_the_tracking_defaults(default_tools, metadata, navigated, tmp_path):
    image = _ome_tiff(tmp_path / "data" / "confocal" / "embryo.ome.tif", lattice=False)
    out = default_tools.bfs_propose_params([_change("raw", str(image))])
    assert "tracking_profile" not in out
    check = default_tools.bfs_check_setup(["preprocess", "segment", "track"])
    assert "tracking_profile" not in check
    params = load_params_csv(default_tools.session.params_csv)
    assert params["track_profile"] == "auto" and params["track_max_gap"] != "6"
    assert "tracking" not in navigated
