"""Voxel sizes must tell a user override from a value copied from file metadata (#792).

``voxel_xy_um`` / ``voxel_z_um`` win over every file's own metadata, so a stored
number that cannot say where it came from forces each writer to guess. Save &
Mark Complete guessed "overwrite", which reverted a corrected Z spacing to the
file's value; the page render guessed "fill only when blank", which kept an
earlier file's spacing for the next one. ``<key>_from_file`` records what the
image data reported, and a value that differs from it is an override.
"""

from __future__ import annotations

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.voxel_sampling import FILE_REPORTED_NO_VALUE, voxel_file_updates, voxel_follows_file
from bfs2.ui.streamlit_app.pages import load_data

pytestmark = pytest.mark.unit

_3D = {"channels": [], "num_channels": 0, "voxel_size_x_um": 0.145, "voxel_size_z_um": 0.5}


def _sync(monkeypatch, meta, params, **kwargs):
    """Run Save & Mark Complete's metadata sync; return the resulting params."""
    state = dict(params)
    monkeypatch.setattr(load_data, "get_state", lambda key: meta if key == "bio_metadata" else None)
    monkeypatch.setattr(load_data, "get_params", lambda: dict(state))
    monkeypatch.setattr(load_data, "set_param", lambda key, value: state.__setitem__(key, value))
    load_data.sync_metadata_to_params(**kwargs)
    return state


def test_sync_metadata_save_keeps_a_hand_edited_z_spacing(monkeypatch):
    """The file said 0.5 and the user corrected the CSV to 0.3: Save must not undo that."""
    params = {"voxel_xy_um": "0.145", "voxel_xy_um_from_file": "0.145", "voxel_z_um": "0.3"}
    params["voxel_z_um_from_file"] = "0.5"

    state = _sync(monkeypatch, _3D, params)

    assert state["voxel_z_um"] == "0.3", "Save reverted the user's Z spacing to the file's"
    assert state["anisotropy_ratio"] == str(0.3 / 0.145), "the ratio must follow the value the run uses"


def test_sync_metadata_save_moves_a_file_derived_value_to_the_new_file(monkeypatch):
    params = {"voxel_xy_um": "0.2", "voxel_xy_um_from_file": "0.2", "voxel_z_um": "1.0"}
    params["voxel_z_um_from_file"] = "1.0"

    state = _sync(monkeypatch, _3D, params)

    assert (state["voxel_xy_um"], state["voxel_z_um"]) == ("0.145", "0.5")
    assert (state["voxel_xy_um_from_file"], state["voxel_z_um_from_file"]) == ("0.145", "0.5")


def test_sync_metadata_save_keeps_an_override_across_a_file_that_reports_its_value(monkeypatch):
    """Override 0.3 over 0.5; a file reporting 0.3, then one reporting 0.4: 0.3 must survive.

    Moving the record to 0.3 on the second file made the override read as
    file-derived, so the third file replaced it.
    """
    state = {"voxel_z_um": "0.3", "voxel_z_um_from_file": "0.5"}
    for z in (0.3, 0.4):
        state = _sync(monkeypatch, {**_3D, "voxel_size_z_um": z}, state)

    assert state["voxel_z_um"] == "0.3"


def test_sync_metadata_save_clears_a_file_derived_z_for_a_2d_file(monkeypatch):
    params = {"voxel_z_um": "0.5", "voxel_z_um_from_file": "0.5", "anisotropy_ratio": "3.4"}

    state = _sync(monkeypatch, {**_3D, "voxel_size_z_um": None}, params)

    assert state["voxel_z_um"] == ""
    assert state["voxel_z_um_from_file"] == FILE_REPORTED_NO_VALUE
    assert state["anisotropy_ratio"] == ""


def test_sync_metadata_save_keeps_an_override_z_for_a_2d_file(monkeypatch):
    params = {"voxel_z_um": "0.3", "voxel_z_um_from_file": "0.5"}

    state = _sync(monkeypatch, {**_3D, "voxel_size_z_um": None}, params)

    assert state["voxel_z_um"] == "0.3"


def test_sync_metadata_save_in_file_table_mode_never_clears_z(monkeypatch):
    """One 2-D file of a multi-file project is no evidence against the others' Z."""
    params = {"voxel_z_um": "0.5", "voxel_z_um_from_file": "0.5"}

    state = _sync(monkeypatch, {**_3D, "voxel_size_z_um": None}, params, clear_unknown=False)

    assert state["voxel_z_um"] == "0.5"


def test_sync_metadata_save_leaves_tiff_folder_voxels_to_their_setup(monkeypatch):
    params = {"voxel_z_um": "0.3", "voxel_z_um_from_file": "0.3"}

    state = _sync(monkeypatch, _3D, params, include_voxels=False)

    assert state["voxel_z_um"] == "0.3"


def test_sync_metadata_save_legacy_project_still_follows_the_file(monkeypatch):
    """No record yet: Save keeps today's overwrite, and records one for next time."""
    state = _sync(monkeypatch, _3D, {"voxel_z_um": "1.0"})

    assert state["voxel_z_um"] == "0.5"
    assert state["voxel_z_um_from_file"] == "0.5"


def test_voxel_param_updates_replaces_a_stale_file_derived_value():
    """The page render used to fill only when blank, so the previous file's value stuck."""
    params = {"voxel_xy_um": "0.2", "voxel_xy_um_from_file": "0.2", "voxel_z_um": "1.0"}
    params["voxel_z_um_from_file"] = "1.0"

    updates = load_data.voxel_param_updates(_3D, params)

    assert (updates["voxel_xy_um"], updates["voxel_z_um"]) == ("0.145", "0.5")
    assert updates["anisotropy_ratio"] == str(0.5 / 0.145)


def test_voxel_param_updates_legacy_render_only_fills_blanks():
    updates = load_data.voxel_param_updates(_3D, {"voxel_xy_um": "0.2", "voxel_z_um": ""})

    assert "voxel_xy_um" not in updates
    assert "voxel_xy_um_from_file" not in updates, "recording 0.145 would make the legacy 0.2 a permanent override"
    assert updates["voxel_z_um"] == "0.5"


def test_voxel_param_updates_inspector_row_without_z_keeps_z():
    params = {"voxel_z_um": "0.5", "voxel_z_um_from_file": "0.5"}

    updates = load_data.voxel_param_updates({**_3D, "voxel_size_z_um": None}, params, clear_unknown=False)

    assert "voxel_z_um" not in updates and "voxel_z_um_from_file" not in updates


def test_voxel_follows_file_ignores_excel_number_reformatting():
    assert voxel_follows_file({"voxel_z_um": "0.5", "voxel_z_um_from_file": "0.50"}, "voxel_z_um")
    assert not voxel_follows_file({"voxel_z_um": "0.3", "voxel_z_um_from_file": "0.5"}, "voxel_z_um")
    assert not voxel_follows_file({"voxel_z_um": "0.3", "voxel_z_um_from_file": FILE_REPORTED_NO_VALUE}, "voxel_z_um")
    assert voxel_follows_file({"voxel_z_um": ""}, "voxel_z_um")


def test_voxel_file_updates_ignores_axes_the_metadata_does_not_mention():
    assert voxel_file_updates({"voxel_size_x_um": 0.145}, {"voxel_z_um": "0.5"}, clear_unknown=True) == {
        "voxel_xy_um": "0.145",
        "voxel_xy_um_from_file": "0.145",
    }


def test_voxel_provenance_records_are_registered_so_a_gui_save_keeps_them():
    registered = {row["Parameter"] for row in DEFAULT_PARAMS}
    assert {"voxel_xy_um_from_file", "voxel_z_um_from_file"} <= registered


class _Meta:
    def __init__(self, xy, z):
        self.voxel_size_x_um, self.voxel_size_z_um = xy, z


def _run_csv(monkeypatch, tmp_path, csv_params, input_name, meta):
    from bfs2 import cli_parity

    seen: dict = {}
    reads: list[str] = []
    monkeypatch.setattr(cli_parity, "load_params_csv", lambda _p: dict(csv_params))
    monkeypatch.setattr(
        "bfs2.io.metadata_extractor.extract_metadata", lambda path: reads.append(path) or meta, raising=True
    )
    cli = cli_parity.CSVParityBFS2CLI()
    monkeypatch.setattr(cli, "_run_direct_cli", lambda **kw: seen.update(kw["params"]) or 0)
    csv_path = tmp_path / "p.csv"
    csv_path.write_text("Parameter,Value\n", encoding="utf-8")
    cli._run_from_params_csv(params_csv=str(csv_path), stages="segment", input_path=input_name)
    return seen, reads


def test_cli_params_csv_on_another_input_reads_that_inputs_voxels(monkeypatch, tmp_path):
    csv_params = {"raw": "a.czi", "voxel_xy_um": "0.2", "voxel_xy_um_from_file": "0.2"}
    csv_params |= {"voxel_z_um": "1.0", "voxel_z_um_from_file": "1.0", "anisotropy_ratio": "5.0"}

    seen, _ = _run_csv(monkeypatch, tmp_path, csv_params, "b.czi", _Meta(0.145, 0.5))

    assert (seen["voxel_xy_um"], seen["voxel_z_um"]) == ("0.145", "0.5")
    assert seen["anisotropy_ratio"] == str(0.5 / 0.145)


def test_cli_params_csv_on_another_input_keeps_a_user_override(monkeypatch, tmp_path):
    csv_params = {"raw": "a.czi", "voxel_xy_um": "0.2", "voxel_xy_um_from_file": "0.2"}
    csv_params |= {"voxel_z_um": "0.3", "voxel_z_um_from_file": "1.0"}

    seen, _ = _run_csv(monkeypatch, tmp_path, csv_params, "b.czi", _Meta(0.145, 0.5))

    assert (seen["voxel_xy_um"], seen["voxel_z_um"]) == ("0.145", "0.3")


def test_cli_params_csv_legacy_or_same_input_reads_no_metadata(monkeypatch, tmp_path):
    legacy = {"raw": "a.czi", "voxel_xy_um": "0.2", "voxel_z_um": "1.0"}
    seen, reads = _run_csv(monkeypatch, tmp_path, legacy, "b.czi", _Meta(0.145, 0.5))
    assert reads == [] and seen["voxel_z_um"] == "1.0"

    recorded = {"raw": "a.czi", "voxel_z_um": "1.0", "voxel_z_um_from_file": "1.0", "voxel_xy_um": "0.2"}
    _, reads = _run_csv(monkeypatch, tmp_path, recorded, "a.czi", _Meta(0.145, 0.5))
    assert reads == []


def test_cli_params_csv_on_a_tiff_folder_with_one_axis_clears_the_other(monkeypatch, tmp_path):
    """extract_metadata raises for a TIFF folder missing Z; the CSV's Z belongs to another file.

    Keeping it ran the new folder on the old file's sampling for both axes.
    """
    import pandas as pd

    import bfs2.io.tiff_folder as tiff_folder

    folder = tmp_path / "tiffs"
    folder.mkdir()

    def _raise(_path):
        raise ValueError("Voxel sampling could not be determined for TIFF folder")

    monkeypatch.setattr(
        tiff_folder, "scan_tiff_folder", lambda *_a: pd.DataFrame({"file_path": [str(folder / "a.tif")]})
    )
    monkeypatch.setattr(tiff_folder, "read_tiff_voxel_sizes", lambda _p: {"x": 0.145, "y": 0.145, "z": None})
    csv_params = {"raw": "a.czi", "voxel_xy_um": "0.2", "voxel_xy_um_from_file": "0.2"}
    csv_params |= {"voxel_z_um": "1.0", "voxel_z_um_from_file": "1.0", "anisotropy_ratio": "5.0"}

    from bfs2 import cli_parity

    seen: dict = {}
    monkeypatch.setattr(cli_parity, "load_params_csv", lambda _p: dict(csv_params))
    monkeypatch.setattr("bfs2.io.metadata_extractor.extract_metadata", _raise)
    cli = cli_parity.CSVParityBFS2CLI()
    monkeypatch.setattr(cli, "_run_direct_cli", lambda **kw: seen.update(kw["params"]) or 0)
    csv_path = tmp_path / "p.csv"
    csv_path.write_text("Parameter,Value\n", encoding="utf-8")
    cli._run_from_params_csv(params_csv=str(csv_path), stages="segment", input_path=str(folder))

    assert (seen["voxel_xy_um"], seen["voxel_z_um"], seen["anisotropy_ratio"]) == ("0.145", "", "")


def test_cli_params_csv_unreadable_input_clears_only_file_derived_values(monkeypatch, tmp_path):
    """a.czi's Z must not become b.czi's because b.czi's metadata could not be read; the override stays."""

    def _raise(_path):
        raise OSError("share not mounted")

    csv_params = {"raw": "a.czi", "voxel_z_um": "1.0", "voxel_z_um_from_file": "1.0", "anisotropy_ratio": "5.0"}
    csv_params |= {"voxel_xy_um": "0.2", "voxel_xy_um_from_file": "0.145"}
    from bfs2 import cli_parity

    seen: dict = {}
    monkeypatch.setattr(cli_parity, "load_params_csv", lambda _p: dict(csv_params))
    monkeypatch.setattr("bfs2.io.metadata_extractor.extract_metadata", _raise)
    cli = cli_parity.CSVParityBFS2CLI()
    monkeypatch.setattr(cli, "_run_direct_cli", lambda **kw: seen.update(kw["params"]) or 0)
    csv_path = tmp_path / "p.csv"
    csv_path.write_text("Parameter,Value\n", encoding="utf-8")
    cli._run_from_params_csv(params_csv=str(csv_path), stages="segment", input_path="b.czi")

    assert (seen["voxel_xy_um"], seen["voxel_z_um"], seen["anisotropy_ratio"]) == ("0.2", "", "")
