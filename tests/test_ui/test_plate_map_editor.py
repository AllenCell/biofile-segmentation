"""Unit tests for the Data Viewer plate-map editor (bfs2.ui.dashboard.plate_map_editor)."""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from bfs2.analytics import plate_map
from bfs2.analytics.plate_map import (
    CONCENTRATION_COLUMN,
    CONCENTRATION_UNIT_COLUMN,
    TEMPLATE_COLUMNS,
    dilution_series,
    plate_map_path,
    read_plate_map,
    template_from_scenes,
    validate_plate_map,
)
from bfs2.ui.dashboard import plate_map_editor as pme

pytestmark = pytest.mark.unit

SCENES = [f"plate1_20251118_Nikon1_S{i}" for i in range(12)]
ROLE = pme.ROLE_COLUMN


class FakeStore:
    """The two store methods the editor reads."""

    def __init__(self, scenes, column="scene_id"):
        self._scenes = list(scenes)
        self._column = column
        self.calls: list[str] = []

    def all_columns(self):
        return [self._column, "scene_key", "object_id"]

    def category_values(self, column):
        self.calls.append(column)
        return sorted(self._scenes)  # lexicographic, as DuckDB ORDER BY gives it


def _wiring(root: Path | str = "", scenes=SCENES) -> pme.EditorWiring:
    return pme.EditorWiring(project_root=str(root), scene_ids=lambda: list(scenes))


def _template() -> pd.DataFrame:
    return pme.rows_to_frame(pme.frame_to_rows(template_from_scenes(SCENES)))


def _data_url(data: bytes) -> str:
    return "data:text/csv;base64," + base64.b64encode(data).decode()


# ------------------------------------------------------------------ adapter
def test_store_scene_ids_returns_raw_scene_ids_in_natural_order():
    store = FakeStore(SCENES)
    assert pme.store_scene_ids(store) == SCENES
    assert store.calls == ["scene_id"]


def test_store_scene_ids_falls_back_to_scene_column_names():
    assert pme.store_scene_ids(FakeStore(["p_S1"], column="position")) == ["p_S1"]


def test_store_scene_ids_without_store_or_scene_column_returns_none():
    assert pme.store_scene_ids(None) is None

    class NoScenes(FakeStore):
        def all_columns(self):
            return ["object_id"]

    assert pme.store_scene_ids(NoScenes([])) is None


def test_wiring_from_ctx_reads_cfg_root_then_store_sources_root():
    store = FakeStore(SCENES)
    store.sources = SimpleNamespace(project_root="from_store")
    with_cfg = pme.wiring_from_ctx(SimpleNamespace(store=store, cfg=SimpleNamespace(project_root="from_cfg")))
    assert with_cfg.project_root == "from_cfg"
    assert with_cfg.scene_ids() == SCENES
    without_cfg = pme.wiring_from_ctx(SimpleNamespace(store=store, cfg=SimpleNamespace(project_root="")))
    assert without_cfg.project_root == "from_store"
    empty = pme.wiring_from_ctx(object())
    assert empty.project_root == ""
    assert empty.scene_ids() is None


# ------------------------------------------------------------------ grid <-> frame
def test_rows_to_frame_blanks_become_na_and_template_columns_exist():
    frame = pme.rows_to_frame([{"scene_id": " a_S0 ", "Metadata_Compound": "  ", "Metadata_Extra": 3}])
    assert list(frame.columns) == ["scene_id", *TEMPLATE_COLUMNS, "Metadata_Extra"]
    assert frame.loc[0, "scene_id"] == "a_S0"
    assert pd.isna(frame.loc[0, "Metadata_Compound"])
    assert frame.loc[0, "Metadata_Extra"] == "3"


def test_rows_to_frame_of_nothing_is_an_empty_frame_with_template_columns():
    frame = pme.rows_to_frame(None)
    assert frame.empty
    assert list(frame.columns) == ["scene_id", *TEMPLATE_COLUMNS]


def test_frame_to_rows_round_trips_and_is_json_safe():
    frame = _template()
    frame.loc[0, "Metadata_Compound"] = "DMSO"
    rows = pme.frame_to_rows(frame)
    assert rows[0]["Metadata_Compound"] == "DMSO"
    assert rows[1]["Metadata_Compound"] is None
    assert pme.rows_to_frame(rows).equals(frame)


def test_scene_prefix_strips_the_shared_part_up_to_an_underscore():
    assert pme.scene_prefix(SCENES) == "plate1_20251118_Nikon1_"
    assert pme.scene_prefix(["a_S1"]) == ""
    assert pme.scene_prefix(["fileA_S0", "fileB_S0"]) == ""
    assert pme.scene_prefix(["x_ab_S0", "x_ac_S0", None]) == "x_"


def test_column_defs_scene_read_only_and_dropdowns_for_unit_and_role():
    frame = _template()
    frame.loc[0, ROLE] = "mystery"
    defs = {d["field"]: d for d in pme.column_defs(frame)}
    scene = defs["scene_id"]
    assert scene["editable"] is False and scene["pinned"] == "left"
    assert "slice(23)" in scene["valueFormatter"]["function"]  # len("plate1_20251118_Nikon1_")
    assert scene["width"] == 90 and "flex" not in scene  # "S11" is short; the floor applies
    assert defs["Metadata_Compound"]["minWidth"] > defs["Metadata_Well"]["minWidth"]
    assert defs[CONCENTRATION_UNIT_COLUMN]["cellEditorParams"]["values"] == ["", "nM", "uM", "mM"]
    role = defs[ROLE]
    assert role["refData"]["negcon"] == "Negative control"
    assert role["refData"]["mystery"] == "mystery"  # an unknown value still displays
    assert role["cellEditorParams"]["values"][:5] == ["", "vehicle", "negcon", "poscon", "trt"]
    assert defs["Metadata_Compound"]["headerName"] == "Compound"


def test_column_defs_single_scene_shows_full_ids():
    defs = pme.column_defs(pme.rows_to_frame([{"scene_id": "a_very_long_scene_identifier_" * 3}]))
    assert "valueFormatter" not in defs[0]
    assert defs[0]["width"] == 360  # capped


def test_merge_with_template_adds_missing_scenes_in_natural_order():
    saved = pd.DataFrame({"scene_id": [SCENES[10], SCENES[2]], "Metadata_Compound": ["A", "B"]})
    merged = pme.merge_with_template(saved, SCENES)
    assert list(merged["scene_id"]) == SCENES
    assert merged.set_index("scene_id").loc[SCENES[10], "Metadata_Compound"] == "A"
    assert merged["Metadata_Compound"].notna().sum() == 2


def test_merge_with_template_without_known_scenes_keeps_rows():
    saved = pd.DataFrame({"scene_id": ["z_S2", "z_S10", "z_S1"]})
    assert list(pme.merge_with_template(saved, None)["scene_id"]) == ["z_S1", "z_S2", "z_S10"]


# ------------------------------------------------------------------ load
def test_load_editor_frame_without_a_file_is_the_template(tmp_path):
    frame, message, color = pme.load_editor_frame(str(tmp_path), SCENES)
    assert list(frame["scene_id"]) == SCENES
    assert "No plate map yet" in message and color == "blue"


def test_load_editor_frame_reads_the_saved_map(tmp_path):
    frame = _template()
    frame.loc[0, "Metadata_Compound"] = "DMSO"
    plate_map.write_plate_map(plate_map_path(tmp_path), frame, SCENES)
    loaded, message, _ = pme.load_editor_frame(str(tmp_path), SCENES)
    assert loaded.loc[0, "Metadata_Compound"] == "DMSO"
    assert len(loaded) == len(SCENES)
    assert message.startswith("Loaded")


def test_load_editor_frame_reports_an_unreadable_file(tmp_path):
    path = plate_map_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("Compound\nDMSO\n", encoding="utf-8")
    frame, message, color = pme.load_editor_frame(str(tmp_path), SCENES)
    assert color == "red" and "could not be read" in message
    assert list(frame["scene_id"]) == SCENES


def test_load_editor_frame_without_project_root():
    frame, message, color = pme.load_editor_frame("", SCENES)
    assert color == "red" and "no project folder" in message
    assert len(frame) == len(SCENES)


# ------------------------------------------------------------------ assign / clear
def test_assign_values_sets_only_filled_fields_on_selected_scenes():
    frame = _template()
    frame.loc[1, "Metadata_Replicate"] = "r9"
    out, message = pme.assign_values(frame, SCENES[:2], compound=" Taxol ", replicate="", role="trt")
    assert list(out.loc[:1, "Metadata_Compound"]) == ["Taxol", "Taxol"]
    assert out.loc[1, "Metadata_Replicate"] == "r9"  # blank field: unchanged
    assert pd.isna(out.loc[2, "Metadata_Compound"])
    assert "2 scene(s)" in message


def test_assign_values_concentration_in_nm_is_stored_in_um():
    out, _ = pme.assign_values(_template(), SCENES[:1], concentration=500, unit="nM")
    canonical = validate_plate_map(out, SCENES).frame
    assert canonical.loc[0, CONCENTRATION_COLUMN] == "0.5"
    assert canonical.loc[0, CONCENTRATION_UNIT_COLUMN] == "uM"


def test_assign_vehicle_writes_concentration_zero():
    out, _ = pme.assign_values(_template(), SCENES[3:5], role="vehicle", compound="DMSO")
    assert list(out.loc[3:4, CONCENTRATION_COLUMN]) == ["0", "0"]
    assert list(out.loc[3:4, ROLE]) == ["vehicle", "vehicle"]


def test_assign_vehicle_with_a_dose_raises():
    with pytest.raises(ValueError, match="vehicle well is dose 0"):
        pme.assign_values(_template(), SCENES[:1], role="vehicle", concentration=5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "Nothing to assign"),
        ({"concentration": 1, "unit": "ug/mL"}, "not a molar unit"),
    ],
)
def test_assign_values_rejects_empty_or_unreadable_input(kwargs, match):
    with pytest.raises(ValueError, match=match):
        pme.assign_values(_template(), SCENES[:1], **kwargs)


def test_assign_values_needs_a_selection():
    with pytest.raises(ValueError, match="Tick the scenes"):
        pme.assign_values(_template(), [], compound="X")


def test_clear_values_blanks_treatment_but_keeps_layout():
    frame = _template()
    frame.loc[0, ["Metadata_Plate", "Metadata_Well", "Metadata_Compound", ROLE]] = ["P1", "A01", "X", "trt"]
    out, message = pme.clear_values(frame, SCENES[:1])
    assert out.loc[0, "Metadata_Plate"] == "P1" and out.loc[0, "Metadata_Well"] == "A01"
    assert pd.isna(out.loc[0, "Metadata_Compound"]) and pd.isna(out.loc[0, ROLE])
    assert "kept" in message


# ------------------------------------------------------------------ dilution series
def test_fill_series_three_fold_over_eight_scenes_high_to_low():
    out, message = pme.fill_series(_template(), SCENES[:8], top=10, unit="uM", factor=3, compound="Staurosporine")
    assert list(out.loc[:7, CONCENTRATION_COLUMN]) == dilution_series(10, 3, 8)
    assert list(out.loc[:7, ROLE]) == ["trt"] * 8
    assert set(out.loc[:7, "Metadata_Compound"]) == {"Staurosporine"}
    assert out.loc[8:, CONCENTRATION_COLUMN].isna().all()
    assert "8-step 3-fold" in message and "10 to 0.004572" in message


def test_fill_series_low_to_high_reverses_the_order():
    out, message = pme.fill_series(_template(), SCENES[:4], top=1, unit="mM", factor=10, ascending=True)
    assert list(out.loc[:3, CONCENTRATION_COLUMN]) == ["1", "10", "100", "1000"]
    assert "1 to 1000" in message


def test_fill_series_steps_repeat_the_series_over_the_selection():
    out, _ = pme.fill_series(_template(), SCENES[:8], top=100, unit="nM", factor=2, steps=4)
    assert list(out.loc[:7, CONCENTRATION_COLUMN]) == dilution_series(0.1, 2, 4) * 2


def test_fill_series_keeps_an_existing_role():
    frame, _ = pme.assign_values(_template(), SCENES[:1], role="poscon")
    out, _ = pme.fill_series(frame, SCENES[:2], top=1, factor=2)
    assert list(out.loc[:1, ROLE]) == ["poscon", "trt"]


def test_fill_series_along_plate_rows_uses_wells():
    frame = _template()
    frame.loc[:3, "Metadata_Well"] = ["A01", "A02", "B01", "B02"]
    out, _ = pme.fill_series(frame, SCENES[:4], top=10, factor=10, steps=2, direction="row")
    assert list(out.loc[:3, CONCENTRATION_COLUMN]) == ["10", "1", "10", "1"]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"top": None}, "top"),
        ({"top": 1, "factor": ""}, "dilution factor"),
        ({"top": 1, "direction": "row"}, "Enter Steps"),
        ({"top": 1, "direction": "row", "steps": 3}, "no well such as A01"),
        ({"top": 1, "steps": 3}, "do not split into 3-step"),
        ({"top": 1, "factor": 1}, "above 1"),
    ],
)
def test_fill_series_errors_are_actionable(kwargs, match):
    with pytest.raises(ValueError, match=match):
        pme.fill_series(_template(), SCENES[:4], **kwargs)


# ------------------------------------------------------------------ problems and save
def test_editor_problems_flags_a_dosed_vehicle_as_an_error():
    frame, _ = pme.assign_values(_template(), SCENES[:1], role="vehicle")
    frame.loc[0, CONCENTRATION_COLUMN] = "5"
    errors, _ = pme.editor_problems(frame, SCENES)
    assert any("Vehicle but have a concentration above 0" in e for e in errors)


def test_editor_problems_warns_on_undosed_vehicle_and_unknown_roles():
    frame = _template()
    frame.loc[0, ROLE] = "vehicle"
    frame.loc[1, ROLE] = "DMSO-ctrl"
    errors, warnings = pme.editor_problems(frame, SCENES)
    assert not errors
    assert any("Vehicle with no Conc." in w for w in warnings)
    assert any("'DMSO-ctrl'" in w and "treats it as a sample" in w for w in warnings)


def test_editor_problems_skips_unreadable_concentrations_reported_elsewhere():
    frame = _template()
    frame.loc[0, [ROLE, CONCENTRATION_COLUMN]] = ["vehicle", "lots"]
    errors, _ = pme.editor_problems(frame, SCENES)
    assert len(errors) == 1 and "cannot read 'lots'" in errors[0]


def test_save_editor_frame_writes_a_file_the_features_parser_reads(tmp_path):
    frame, _ = pme.fill_series(_template(), SCENES[:8], top=10, factor=3, compound="X")
    frame, _ = pme.assign_values(frame, SCENES[8:10], role="vehicle", compound="DMSO")
    path, errors, warnings = pme.save_editor_frame(str(tmp_path), frame, SCENES)
    assert path == plate_map_path(tmp_path) and not errors
    assert any("Metadata_Plate is blank" in w for w in warnings)
    assert b"\r\n" not in path.read_bytes()
    back = read_plate_map(path, SCENES)
    assert list(back.loc[:7, CONCENTRATION_COLUMN]) == dilution_series(10, 3, 8)
    assert list(back.loc[8:9, ROLE]) == ["vehicle", "vehicle"]


def test_save_editor_frame_refuses_a_blank_map(tmp_path):
    path, errors, _ = pme.save_editor_frame(str(tmp_path), _template(), SCENES)
    assert path is None and any("Nothing to save" in e for e in errors)
    assert not plate_map_path(tmp_path).exists()


def test_save_editor_frame_refuses_errors_and_keeps_the_old_file(tmp_path):
    good, _ = pme.assign_values(_template(), SCENES[:1], compound="A")
    pme.save_editor_frame(str(tmp_path), good, SCENES)
    before = plate_map_path(tmp_path).read_bytes()
    bad = good.copy()
    bad.loc[0, CONCENTRATION_COLUMN] = "ten"
    path, errors, _ = pme.save_editor_frame(str(tmp_path), bad, SCENES)
    assert path is None and any("cannot read 'ten'" in e for e in errors)
    assert plate_map_path(tmp_path).read_bytes() == before


def test_save_editor_frame_without_project_root():
    path, errors, _ = pme.save_editor_frame("", _template(), SCENES)
    assert path is None and "download the CSV" in errors[0]


def test_save_editor_frame_reports_an_unwritable_folder(tmp_path, monkeypatch):
    def deny(*_args, **_kwargs):
        raise PermissionError("Access is denied")

    monkeypatch.setattr(pme, "write_plate_map", deny)
    frame, _ = pme.assign_values(_template(), SCENES[:1], compound="A")
    path, errors, _ = pme.save_editor_frame(str(tmp_path), frame, SCENES)
    assert path is None and "must be writable" in errors[0] and "feat_plate_metadata_csv" in errors[0]


def test_save_editor_frame_passes_on_plate_map_errors(tmp_path, monkeypatch):
    def reject(path, *_args, **_kwargs):
        raise plate_map.PlateMapError(path, ["late problem"])

    monkeypatch.setattr(pme, "write_plate_map", reject)
    frame, _ = pme.assign_values(_template(), SCENES[:1], compound="A")
    path, errors, _ = pme.save_editor_frame(str(tmp_path), frame, SCENES)
    assert path is None and errors == ["late problem"]


def test_plate_map_csv_text_is_byte_identical_to_the_saved_file(tmp_path):
    frame, _ = pme.fill_series(_template(), SCENES[:4], top=1, factor=2, compound="X")
    path, _, _ = pme.save_editor_frame(str(tmp_path), frame, SCENES)
    assert pme.plate_map_csv_text(frame, SCENES).encode("utf-8") == path.read_bytes()


# ------------------------------------------------------------------ upload
def test_parse_upload_reads_a_valid_csv_and_adds_missing_scenes():
    data = (
        f"scene_id,Metadata_Plate,Metadata_Well,Metadata_Concentration,Compound\n{SCENES[1]},P1,a1,100 nM,X\n"
    ).encode()
    result = pme.parse_upload(_data_url(data), "map.csv", SCENES)
    assert result.frame is not None and not result.errors
    row = result.frame.set_index("scene_id").loc[SCENES[1]]
    assert row[CONCENTRATION_COLUMN] == "0.1" and row["Metadata_Well"] == "A01"
    assert len(result.frame) == len(SCENES)
    assert "11 project scene(s)" in result.message
    assert "['Compound'] were ignored" in result.message


def test_parse_upload_reads_parquet():
    pytest.importorskip("pyarrow")
    import io

    buffer = io.BytesIO()
    pd.DataFrame({"scene_id": SCENES[:1], "Metadata_Plate": ["P"], "Metadata_Well": ["B02"]}).to_parquet(buffer)
    result = pme.parse_upload(_data_url(buffer.getvalue()), "map.parquet", SCENES)
    assert result.frame is not None
    assert result.frame.set_index("scene_id").loc[SCENES[0], "Metadata_Well"] == "B02"


@pytest.mark.parametrize(
    ("name", "data", "match"),
    [
        ("map.csv", b"Compound,Concentration\nDMSO,0\n", "neither a 'scene_id' column"),
        ("map.csv", b"scene_id,Metadata_Compound\nX,DMSO\n", "missing Metadata_Plate"),
        ("map.csv", b"", "not a plate map BFS can read"),
        ("map.csv", bytes(range(256)) * 8, "not a plate map BFS can read"),
        ("map.xlsx", b"PK", "not a .csv or .parquet"),
    ],
)
def test_parse_upload_rejects_malformed_files_with_a_reason(name, data, match):
    result = pme.parse_upload(_data_url(data), name, SCENES)
    assert result.frame is None
    assert match in result.errors[0]
    assert "upload." not in result.errors[0]  # the temp file's name is replaced by the upload's


def test_parse_upload_rejects_scenes_the_project_does_not_have():
    data = b"scene_id,Metadata_Plate,Metadata_Well\nS0,,\n"
    result = pme.parse_upload(_data_url(data), "short.csv", SCENES)
    assert result.frame is None
    assert result.errors[0] == "short.csv was not loaded."
    assert any("look like short scene names" in e for e in result.errors[1:])


def test_parse_upload_rejects_a_broken_data_url():
    assert "try uploading it again" in pme.parse_upload("no-comma", "map.csv", SCENES).errors[0]
    assert "try uploading it again" in pme.parse_upload("data:,***", "map.csv", SCENES).errors[0]


# ------------------------------------------------------------------ selection
def test_selected_scene_ids_accepts_rows_and_ids_forms():
    assert pme.selected_scene_ids([{"scene_id": "a"}, {"other": 1}, "junk"]) == ["a"]
    assert pme.selected_scene_ids({"ids": ["a", None, "b"]}) == ["a", "b"]
    assert pme.selected_scene_ids(None) == []
    assert pme.selected_scene_ids("a") == []


def test_selection_summary_counts_ticked_rows():
    assert pme.selection_summary([]).startswith("No scenes ticked")
    assert pme.selection_summary([{"scene_id": "a"}, {"scene_id": "b"}]) == "2 scene(s) ticked."


# ------------------------------------------------------------------ actions
def test_handle_action_open_and_close(tmp_path):
    opened = pme.handle_action("open", {}, _wiring(tmp_path))
    assert opened.opened is True and opened.clear_selection and len(opened.frame) == len(SCENES)
    assert pme.handle_action("close", {}, _wiring(tmp_path)) == pme.ActionResult(opened=False)


def test_handle_action_fill_then_save_bumps_the_revision(tmp_path):
    rows = pme.frame_to_rows(_template())
    values = {
        "row_data": rows,
        "selected": [{"scene_id": s} for s in SCENES[:8]],
        "f_top": 10,
        "f_unit": "uM",
        "f_factor": 3,
        "f_direction": "scene",
        "f_order": "descending",
    }
    filled = pme.handle_action("fill", values, _wiring(tmp_path))
    assert filled.color == "blue" and filled.frame is not None and not filled.bump_rev
    saved = pme.handle_action("save", {"row_data": pme.frame_to_rows(filled.frame)}, _wiring(tmp_path))
    assert saved.bump_rev and saved.color == "green" and plate_map_path(tmp_path).exists()


def test_handle_action_reports_errors_without_changing_the_grid(tmp_path):
    rows = pme.frame_to_rows(_template())
    result = pme.handle_action("assign", {"row_data": rows, "selected": []}, _wiring(tmp_path))
    assert result.frame is None and result.color == "red" and "Tick the scenes" in result.message
    not_saved = pme.handle_action("save", {"row_data": rows}, _wiring(tmp_path))
    assert not not_saved.bump_rev and not_saved.message == "Not saved."
    assert any("Nothing to save" in d for d in not_saved.details)


def test_handle_action_assign_and_clear(tmp_path):
    rows = pme.frame_to_rows(_template())
    selected = {"ids": SCENES[:2]}
    assigned = pme.handle_action(
        "assign", {"row_data": rows, "selected": selected, "a_role": "negcon"}, _wiring(tmp_path)
    )
    assert list(assigned.frame.loc[:1, ROLE]) == ["negcon", "negcon"]
    cleared = pme.handle_action(
        "clear", {"row_data": pme.frame_to_rows(assigned.frame), "selected": selected}, _wiring(tmp_path)
    )
    assert cleared.frame[ROLE].isna().all()


def test_handle_action_upload(tmp_path):
    assert pme.handle_action("upload", {"upload": None}, _wiring(tmp_path)) == pme.ActionResult()
    bad = pme.handle_action("upload", {"upload": _data_url(b"a\n1\n"), "filename": "x.csv"}, _wiring(tmp_path))
    assert bad.frame is None and bad.color == "red"
    data = f"scene_id,Metadata_Plate,Metadata_Well\n{SCENES[0]},P,A01\n".encode()
    good = pme.handle_action("upload", {"upload": _data_url(data), "filename": "x.csv"}, _wiring(tmp_path))
    assert good.frame is not None and good.clear_selection


def test_handle_action_unknown_trigger_is_an_error_message(tmp_path):
    result = pme.handle_action("explode", {"row_data": []}, _wiring(tmp_path))
    assert result.color == "red" and "Unknown plate-map editor action" in result.message


# ------------------------------------------------------------------ Dash layer
def _ids(node, found):
    """Every string id in a Dash component tree."""
    if isinstance(node, (list, tuple)):
        for child in node:
            _ids(child, found)
        return found
    if not hasattr(node, "to_plotly_json"):
        return found
    if isinstance(getattr(node, "id", None), str):
        found.add(node.id)
    for name in ("children", "leftSection", "label", "legend"):
        _ids(getattr(node, name, None), found)
    return found


def _ctx(root):
    return SimpleNamespace(store=FakeStore(SCENES), cfg=SimpleNamespace(project_root=str(root)))


def test_components_and_register_only_use_ids_the_module_creates(tmp_path):
    pytest.importorskip("dash")
    pytest.importorskip("dash_mantine_components")
    pytest.importorskip("dash_ag_grid")
    pytest.importorskip("dash_iconify")
    from dash import Dash

    layout = pme.components(_ctx(tmp_path))
    ids = _ids(layout, set())
    assert {pme.OPEN_ID, pme.MODAL_ID, pme.GRID_ID, pme.REV_STORE_ID, pme.DOWNLOAD_ID, pme.UPLOAD_ID} <= ids
    assert all(i.startswith("dv-pme-") for i in ids)

    app = Dash(__name__)
    pme.register(app, _ctx(tmp_path))
    used = set()
    outputs = set()
    for key, spec in app.callback_map.items():
        used |= {dep["id"] for dep in spec["inputs"] + spec["state"]}
        outputs |= {part.rsplit(".", 1)[0] for part in key.strip(".").split("...")}
    assert used <= ids, used - ids
    assert outputs <= ids, outputs - ids
    assert pme.REV_STORE_ID in outputs and pme.PROBLEMS_ID in outputs and pme.DOWNLOAD_ID in outputs
    assert len(app.callback_map) == 4


def test_components_without_project_root_says_so():
    pytest.importorskip("dash_mantine_components")
    pytest.importorskip("dash_ag_grid")
    pytest.importorskip("dash_iconify")
    modal = pme.components(SimpleNamespace(store=None, cfg=None))[1]
    assert "(no project folder)" in str(modal.to_plotly_json())


def test_message_and_problem_blocks_render():
    pytest.importorskip("dash_mantine_components")
    assert pme._message(None, "red") is None
    alert = pme._message("Not saved.", "red", ["a", "b"])
    assert alert.color == "red" and "'a'" in str(alert.to_plotly_json())
    assert pme._problems([], []).children == "No problems found."
    both = pme._problems(["e1"], ["w1"])
    assert len(both.children) == 2
