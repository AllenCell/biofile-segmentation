"""Plate-map sidecar I/O for the Data Viewer (bfs2.analytics.plate_map)."""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.analytics import plate_map as pm
from bfs2.io.plate_metadata import attach_plate_metadata, load_plate_metadata

pytestmark = pytest.mark.unit

_STEM = "3500008437_20260217_Nikon0_1stpass"


def _scenes(n: int) -> list[str]:
    return [f"{_STEM}_S{i}" for i in range(n)]


def _plate_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- paths


def test_plate_map_path_is_inside_the_data_viewer_folder(tmp_path):
    assert pm.plate_map_path(tmp_path) == tmp_path / ".data_viewer" / "plate_map.csv"
    assert not (tmp_path / ".data_viewer").exists()


# ------------------------------------------------------------ concentrations


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        ("10 uM", None, 10.0),
        ("10 µM", None, 10.0),  # micro sign
        ("10 μM", None, 10.0),  # Greek mu
        ("100nM", None, 0.1),
        ("1 mM", None, 1000.0),
        ("1e-6 M", None, 1.0),
        ("250 pM", None, 0.00025),
        ("0.5", "nM", 0.0005),
        ("0.3", "nM", 0.0003),
        ("10 nm", None, 0.01),  # lower-case two-letter unit
        ("10 uM", "uM", 10.0),  # unit in both places, agreeing
        (".5 uM", None, 0.5),
        (2.5, "uM", 2.5),
        ("0", None, 0.0),  # zero needs no unit
    ],
)
def test_concentration_to_um_converts_molar_units(value, unit, expected):
    assert pm.concentration_to_um(value, unit) == pytest.approx(expected, rel=1e-12)


def test_concentration_to_um_converts_exactly_without_float_noise():
    # A float multiply gives 0.07 * 1e-3 = 7.000000000000001e-05 and 1.7 * 1e-6 = 1.6999999999999998e-06;
    # the Decimal path gives the double nearest the exact value.
    assert 0.07 * 1e-3 != 7e-05
    assert pm.concentration_to_um("0.07 nM") == 7e-05
    assert pm.concentration_to_um("1.7", "pM") == 1.7e-06
    assert pm.concentration_to_um("1e-6 M") == 1.0


@pytest.mark.parametrize("value", [None, "", "   ", pd.NA, float("nan")])
def test_concentration_to_um_blank_is_none(value):
    assert pm.concentration_to_um(value) is None


@pytest.mark.parametrize(
    ("value", "unit", "words"),
    [
        ("0.5", None, ["no unit", "Metadata_ConcentrationUnit"]),
        ("DMSO", None, ["cannot read 'DMSO'", "Metadata_Compound"]),
        ("5 mg/mL", None, ["not a molar unit", "nM"]),
        ("5", "%", ["not a molar unit"]),
        ("10 nM", "uM", ["says nM", "says uM"]),
        ("-1 uM", None, ["positive"]),
        ("1e999 uM", None, ["positive"]),
        ("1,000 nM", None, ["cannot read"]),
    ],
)
def test_concentration_to_um_rejects_with_an_actionable_message(value, unit, words):
    with pytest.raises(ValueError) as exc:
        pm.concentration_to_um(value, unit)
    for word in words:
        assert word in str(exc.value)


# ------------------------------------------------------------------- sorting


def test_metadata_sort_key_orders_numbers_by_value():
    assert sorted(["10", "3", "0.1", "1"], key=pm.metadata_sort_key) == ["0.1", "1", "3", "10"]


def test_metadata_sort_key_orders_text_naturally():
    scenes = [f"{_STEM}_S10", f"{_STEM}_S2", f"{_STEM}_S1", f"{_STEM}_S0"]
    assert sorted(scenes, key=pm.metadata_sort_key) == [f"{_STEM}_S{i}" for i in (0, 1, 2, 10)]
    assert sorted(["A10", "a2", "B1", "A02"], key=pm.metadata_sort_key) == ["A02", "a2", "A10", "B1"]


def test_metadata_sort_key_puts_numbers_then_text_then_blanks_and_never_raises():
    values = ["DMSO", None, "10", "", "nan", "inf", "1e-3", pd.NA, "x²", "1"]
    assert sorted(values, key=pm.metadata_sort_key)[:3] == ["1e-3", "1", "10"]
    ordered = sorted(values, key=pm.metadata_sort_key)
    assert all(pm.metadata_sort_key(v)[0] == 2 for v in ordered[-3:])  # None, "" and NA last
    assert set(ordered[3:-3]) == {"DMSO", "inf", "nan", "x²"}


# ------------------------------------------------------------------ template


def test_template_from_scenes_has_one_blank_row_per_scene_in_natural_order():
    frame = pm.template_from_scenes([*reversed(_scenes(12)), _scenes(1)[0], None, ""])
    assert frame["scene_id"].tolist() == _scenes(12)
    assert frame.columns.tolist() == ["scene_id", *pm.TEMPLATE_COLUMNS]
    assert frame.drop(columns="scene_id").isna().all().all()
    assert all(isinstance(dtype, pd.StringDtype) for dtype in frame.dtypes)


def test_template_from_scenes_fills_the_plate_and_validates_cleanly():
    frame = pm.template_from_scenes(_scenes(3), plate=" 3500008437 ")
    assert frame["Metadata_Plate"].tolist() == ["3500008437"] * 3
    check = pm.validate_plate_map(frame, known_scenes=_scenes(3))
    assert check.ok and check.warnings == ()


# ---------------------------------------------------------------- validation


def test_validate_requires_a_scene_id_column():
    check = pm.validate_plate_map(_plate_frame([{"scene": "S0", "Metadata_Plate": "P"}]))
    assert not check.ok
    assert "no scene_id column" in check.errors[0] and "'scene'" in check.errors[0]


def test_validate_prefixes_columns_and_drops_site_table_bookkeeping():
    frame = _plate_frame(
        [{"scene_id": "s1", "path": "/raw/s1", "scene_index": 0, "Compound": "drugX", "Metadata_Plate": "P"}]
    )
    check = pm.validate_plate_map(frame)
    assert check.ok
    assert check.frame.columns.tolist() == ["scene_id", "Metadata_Plate", "Metadata_Well", "Metadata_Compound"]
    assert check.frame.loc[0, "Metadata_Compound"] == "drugX"


def test_validate_rejects_a_column_that_clashes_once_prefixed():
    check = pm.validate_plate_map(_plate_frame([{"scene_id": "s1", "Compound": "a", "Metadata_Compound": "b"}]))
    assert not check.ok and "Metadata_Compound" in check.errors[0]


def test_validate_makes_every_value_text_and_whole_floats_integers():
    frame = pd.DataFrame(
        {"scene_id": ["s1", "s2"], "Metadata_Plate": [3500008437, 3500008437], "Metadata_Replicate": [1.0, None]}
    )
    check = pm.validate_plate_map(frame)
    assert check.ok
    assert check.frame["Metadata_Plate"].tolist() == ["3500008437", "3500008437"]
    assert check.frame.loc[0, "Metadata_Replicate"] == "1"
    assert pd.isna(check.frame.loc[1, "Metadata_Replicate"])
    assert all(isinstance(dtype, pd.StringDtype) for dtype in check.frame.dtypes)


def test_validate_normalizes_wells_strips_values_and_sorts_scenes():
    frame = _plate_frame(
        [
            {"scene_id": "s10", "Metadata_Plate": "P", "Metadata_Well": "b2 ", "Metadata_Compound": " x "},
            {"scene_id": "s2", "Metadata_Plate": "P", "Metadata_Well": "a1", "Metadata_Compound": ""},
        ]
    )
    check = pm.validate_plate_map(frame)
    assert check.ok
    assert check.frame["scene_id"].tolist() == ["s2", "s10"]
    assert check.frame["Metadata_Well"].tolist() == ["A01", "B02"]
    assert check.frame.loc[1, "Metadata_Compound"] == "x"
    assert pd.isna(check.frame.loc[0, "Metadata_Compound"])


def test_validate_drops_identical_rows_but_rejects_conflicting_rows_for_one_scene():
    same = [{"scene_id": "s1", "Metadata_Well": "A1"}, {"scene_id": "s1", "Metadata_Well": "a01"}]
    check = pm.validate_plate_map(_plate_frame(same))
    assert check.ok and len(check.frame) == 1
    conflict = [{"scene_id": "s1", "Metadata_Well": "A1"}, {"scene_id": "s1", "Metadata_Well": "B1"}]
    check = pm.validate_plate_map(_plate_frame(conflict))
    assert any("s1" in e and "more than one row" in e for e in check.errors)


def test_validate_rejects_rows_without_a_scene_and_an_empty_map():
    check = pm.validate_plate_map(_plate_frame([{"scene_id": "s1"}, {"scene_id": " "}]))
    assert any("1 row(s) have no scene_id" in e for e in check.errors)
    check = pm.validate_plate_map(pd.DataFrame({"scene_id": []}))
    assert any("no rows" in e for e in check.errors)


def test_validate_rejects_scenes_the_project_does_not_have():
    frame = _plate_frame([{"scene_id": s} for s in [*_scenes(2), "other_S7"]])
    check = pm.validate_plate_map(frame, known_scenes=_scenes(3))
    (error,) = [e for e in check.errors if "not scenes of this project" in e]
    assert "1 scene(s)" in error and "other_S7" in error and _scenes(1)[0] in error
    assert any("1 of 3 scenes" in w and _scenes(3)[2] in w for w in check.warnings)


def test_validate_hints_at_full_scene_ids_when_given_short_scene_names():
    check = pm.validate_plate_map(_plate_frame([{"scene_id": "S0"}, {"scene_id": "S1"}]), known_scenes=_scenes(2))
    (error,) = [e for e in check.errors if "not scenes of this project" in e]
    assert f"'S0' is '{_STEM}_S0'" in error


def test_validate_allows_numbered_sites_of_one_well_and_same_well_on_other_plates():
    frame = _plate_frame(
        [
            {"scene_id": "s1", "Metadata_Plate": "P1", "Metadata_Well": "A01", "Metadata_Site": "1"},
            {"scene_id": "s2", "Metadata_Plate": "P1", "Metadata_Well": "A01", "Metadata_Site": "2"},
            {"scene_id": "s3", "Metadata_Plate": "P2", "Metadata_Well": "A01"},
            {"scene_id": "s4", "Metadata_Plate": "P2", "Metadata_Well": "A02"},
        ]
    )
    assert pm.validate_plate_map(frame).ok


def test_validate_rejects_two_scenes_in_one_well_without_sites():
    frame = _plate_frame(
        [{"scene_id": "s1", "Metadata_Well": "A01"}, {"scene_id": "s2", "Metadata_Well": "a1"}],
    )
    (error,) = pm.validate_plate_map(frame).errors
    assert "s1, s2" in error and "well A01" in error and "Metadata_Site" in error


def test_validate_rejects_two_scenes_on_one_site_of_a_well():
    frame = _plate_frame(
        [
            {"scene_id": "s1", "Metadata_Plate": "P", "Metadata_Well": "C03", "Metadata_Site": "1"},
            {"scene_id": "s2", "Metadata_Plate": "P", "Metadata_Well": "C03", "Metadata_Site": "1"},
        ]
    )
    (error,) = pm.validate_plate_map(frame).errors
    assert "site 1 of well C03 of plate P" in error


def test_validate_rejects_sites_of_one_well_with_different_treatments():
    frame = _plate_frame(
        [
            {"scene_id": "s1", "Metadata_Well": "A01", "Metadata_Site": "1", "Concentration": "1 uM", "Compound": "x"},
            {"scene_id": "s2", "Metadata_Well": "A01", "Metadata_Site": "2", "Concentration": "3 uM", "Compound": "x"},
        ]
    )
    (error,) = pm.validate_plate_map(frame).errors
    assert "Well A01 has different Metadata_Concentration" in error
    assert "s1: 1" in error and "s2: 3" in error


def test_validate_rewrites_concentrations_in_micromolar():
    frame = _plate_frame(
        [
            {"scene_id": "s1", "Concentration": "100 nM", "ConcentrationUnit": ""},
            {"scene_id": "s2", "Concentration": "0.3", "ConcentrationUnit": "nM"},
            {"scene_id": "s3", "Concentration": "1 mM", "ConcentrationUnit": None},
            {"scene_id": "s4", "Concentration": "0", "ConcentrationUnit": None},
            {"scene_id": "s5", "Concentration": "", "ConcentrationUnit": "nM"},
        ]
    )
    check = pm.validate_plate_map(frame)
    assert check.ok
    assert check.frame["Metadata_Concentration"].tolist()[:4] == ["0.1", "0.0003", "1000", "0"]
    assert check.frame["Metadata_ConcentrationUnit"].tolist()[:4] == ["uM"] * 4
    assert pd.isna(check.frame.loc[4, "Metadata_Concentration"])
    assert pd.isna(check.frame.loc[4, "Metadata_ConcentrationUnit"])


def test_validate_reports_each_unreadable_concentration_once_and_keeps_what_was_written():
    frame = _plate_frame(
        [
            {"scene_id": "s1", "Concentration": "DMSO", "ConcentrationUnit": None},
            {"scene_id": "s2", "Concentration": "DMSO", "ConcentrationUnit": None},
            {"scene_id": "s3", "Concentration": "5", "ConcentrationUnit": None},
            {"scene_id": "s4", "Concentration": "100", "ConcentrationUnit": "nM"},
        ]
    )
    check = pm.validate_plate_map(frame)
    assert len(check.errors) == 2
    assert any("s1, s2" in e and "'DMSO'" in e for e in check.errors)
    assert any("s3" in e and "no unit" in e for e in check.errors)
    # Nothing converted: a 0.1 next to a unit still reading nM would be read as nM again once fixed.
    assert check.frame["Metadata_Concentration"].tolist() == ["DMSO", "DMSO", "5", "100"]
    assert check.frame.loc[3, "Metadata_ConcentrationUnit"] == "nM"


def test_validate_warns_when_scenes_have_no_plate():
    check = pm.validate_plate_map(_plate_frame([{"scene_id": "s1"}, {"scene_id": "s2", "Metadata_Plate": "P"}]))
    assert check.ok
    assert any("Metadata_Plate is blank for 1 scene(s)" in w for w in check.warnings)


def test_plate_map_error_lists_every_problem_and_truncates_the_message():
    errors = [f"problem {i}" for i in range(12)]
    exc = pm.PlateMapError("plate_map.csv", errors)
    assert isinstance(exc, ValueError)
    assert exc.errors == errors
    text = str(exc)
    assert "plate_map.csv has 12 problem(s)" in text and "- problem 9" in text
    assert "problem 10" not in text and "... and 2 more" in text


# ------------------------------------------------------------ write and read


def _dosed_map(n: int = 6) -> pd.DataFrame:
    frame = pm.template_from_scenes(_scenes(n), plate="3500008437")
    frame["Metadata_Compound"] = "drugµ"  # non-ASCII survives the round trip
    return pm.fill_dilution_series(frame, top="10 uM", factor=3, steps=3, direction="scene")


def test_write_plate_map_round_trips_with_lf_endings(tmp_path):
    path = pm.write_plate_map(pm.plate_map_path(tmp_path), _dosed_map(), known_scenes=_scenes(6))
    assert path == tmp_path / ".data_viewer" / "plate_map.csv"
    raw = path.read_bytes()
    assert b"\r\n" not in raw and raw.endswith(b"\n")
    assert raw.decode("utf-8").splitlines()[0].startswith("scene_id,Metadata_Plate,Metadata_Well,")
    back = pm.read_plate_map(path, known_scenes=_scenes(6))
    expected = pm.validate_plate_map(_dosed_map()).frame
    pd.testing.assert_frame_equal(back, expected)
    assert back["Metadata_Concentration"].tolist() == ["10", "3.33333333333", "1.11111111111"] * 2
    assert [f.name for f in path.parent.iterdir()] == ["plate_map.csv"]  # no temp file left behind


def test_written_plate_map_is_a_valid_feat_plate_metadata_csv(tmp_path):
    path = pm.write_plate_map(pm.plate_map_path(tmp_path), _dosed_map())
    plate = load_plate_metadata(path)
    assert plate["scene_id"].tolist() == _scenes(6)
    features = tmp_path / "features.csv"
    pd.DataFrame({"scene_id": _scenes(6), "timepoint": 1, "object_id": 1, "area": 5.0}).to_csv(features, index=False)
    assert attach_plate_metadata(features, plate) == 6
    table = pd.read_csv(features, dtype={"Metadata_Concentration": "string"})
    assert table["Metadata_Concentration"].tolist() == ["10", "3.33333333333", "1.11111111111"] * 2


def test_write_plate_map_replaces_an_existing_file(tmp_path):
    path = pm.plate_map_path(tmp_path)
    pm.write_plate_map(path, pm.template_from_scenes(_scenes(2)))
    pm.write_plate_map(path, _dosed_map(3))
    assert pm.read_plate_map(path)["scene_id"].tolist() == _scenes(3)


def test_write_plate_map_refuses_an_invalid_map_and_leaves_the_file_alone(tmp_path):
    path = pm.write_plate_map(pm.plate_map_path(tmp_path), _dosed_map(3))
    before = path.read_bytes()
    bad = _dosed_map(3)
    bad.loc[0, "Metadata_Concentration"] = "a lot"
    with pytest.raises(pm.PlateMapError) as exc:
        pm.write_plate_map(path, bad)
    assert str(path) in str(exc.value) and "'a lot'" in str(exc.value)
    with pytest.raises(pm.PlateMapError, match="not scenes of this project"):
        pm.write_plate_map(path, _dosed_map(3), known_scenes=["elsewhere_S0"])
    assert path.read_bytes() == before


def test_write_plate_map_is_atomic_when_the_replace_fails(tmp_path, monkeypatch):
    path = pm.write_plate_map(pm.plate_map_path(tmp_path), _dosed_map(3))
    before = path.read_bytes()

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pm.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        pm.write_plate_map(path, _dosed_map(6))
    assert path.read_bytes() == before
    assert [f.name for f in path.parent.iterdir()] == ["plate_map.csv"]


def test_read_plate_map_canonicalizes_a_hand_edited_file(tmp_path):
    path = tmp_path / "plate_map.csv"
    path.write_text(
        "scene_id,Metadata_Plate,Metadata_Well,Metadata_Concentration,Metadata_ConcentrationUnit,Notes\n"
        "s10,P,b2,100 nM,,ignored\n"
        "s2,P,a1,0.5,mM,ignored\n",
        encoding="utf-8",
    )
    frame = pm.read_plate_map(path)
    assert frame["scene_id"].tolist() == ["s2", "s10"]
    assert frame["Metadata_Well"].tolist() == ["A01", "B02"]
    assert frame["Metadata_Concentration"].tolist() == ["500", "0.1"]
    assert "Notes" not in frame.columns  # the features-stage parser keeps only Metadata_* columns


def test_read_plate_map_raises_naming_the_file(tmp_path):
    path = tmp_path / "plate_map.csv"
    path.write_text("scene_id,Metadata_Plate,Metadata_Well\ns1,P,A01\ns2,P,A01\n", encoding="utf-8")
    with pytest.raises(pm.PlateMapError) as exc:
        pm.read_plate_map(path)
    assert str(path) in str(exc.value) and "well A01 of plate P" in str(exc.value)
    with pytest.raises(FileNotFoundError):
        pm.read_plate_map(tmp_path / "missing.csv")


def test_read_plate_map_needs_the_site_table_columns_a_features_run_needs(tmp_path):
    path = tmp_path / "plate_map.csv"
    path.write_text("scene_id,Metadata_Compound\ns1,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Metadata_Plate"):
        pm.read_plate_map(path)


# ---------------------------------------------------------- dilution series


def test_dilution_series_three_fold_nine_steps():
    series = pm.dilution_series(10, 3, 9)
    assert len(series) == 9 and series[0] == "10" and series[1] == "3.33333333333"
    assert float(series[-1]) == pytest.approx(10 / 3**8, rel=1e-11)
    assert pm.dilution_series("1 mM", 10, 3) == ["1000", "100", "10"]
    assert pm.dilution_series(500, 2, 2, unit="nM") == ["0.5", "0.25"]


@pytest.mark.parametrize(
    ("top", "factor", "steps", "words"),
    [(0, 3, 9, "above zero"), (10, 1, 9, "factor must be above 1"), (10, 3, 0, "steps"), (10, 3, 2.5, "steps")],
)
def test_dilution_series_rejects_bad_settings(top, factor, steps, words):
    with pytest.raises(ValueError, match=words):
        pm.dilution_series(top, factor, steps)


def _well_map(rows: str, columns: range, plate: str = "P", sites: int = 1) -> pd.DataFrame:
    records = [
        {"scene_id": f"{plate}_{r}{c:02d}_site{s}", "Metadata_Plate": plate, "Metadata_Well": f"{r}{c}"}
        | ({"Metadata_Site": str(s)} if sites > 1 else {})
        for r in rows
        for c in columns
        for s in range(1, sites + 1)
    ]
    return pd.DataFrame(records)


def _dose(frame: pd.DataFrame, well: str, plate: str = "P") -> set[str]:
    hit = (frame["Metadata_Well"] == well) & (frame["Metadata_Plate"] == plate)
    return set(frame.loc[hit, "Metadata_Concentration"])


def test_fill_dilution_series_row_wise_runs_along_each_plate_row():
    plate = _well_map("ABCDEFGH", range(2, 11))
    filled = pm.fill_dilution_series(plate, top=10, factor=3, steps=9, direction="row", compound="drugX")
    series = pm.dilution_series(10, 3, 9)
    for row in "AH":
        assert [_dose(filled, f"{row}{c:02d}") for c in range(2, 11)] == [{s} for s in series]
    assert set(filled["Metadata_ConcentrationUnit"]) == {"uM"}
    assert set(filled["Metadata_Compound"]) == {"drugX"}
    assert pm.validate_plate_map(filled).ok


def test_fill_dilution_series_column_wise_runs_down_each_plate_column():
    plate = _well_map("ABCDEFGHI", range(1, 3))
    filled = pm.fill_dilution_series(plate, top=1, unit="mM", factor=3, steps=9, direction="column")
    series = pm.dilution_series(1000, 3, 9)
    for column in (1, 2):
        assert [_dose(filled, f"{r}{column:02d}") for r in "ABCDEFGHI"] == [{s} for s in series]


def test_fill_dilution_series_gives_sites_of_one_well_the_same_dose_and_keeps_plates_apart():
    frame = pd.concat([_well_map("A", range(1, 4), "P1", sites=2), _well_map("A", range(4, 7), "P2")])
    filled = pm.fill_dilution_series(frame, top=9, factor=3, steps=3, direction="row")
    assert [_dose(filled, f"A{c:02d}", "P1") for c in (1, 2, 3)] == [{"9"}, {"3"}, {"1"}]
    assert [_dose(filled, f"A{c:02d}", "P2") for c in (4, 5, 6)] == [{"9"}, {"3"}, {"1"}]
    assert pm.validate_plate_map(filled).ok


def test_fill_dilution_series_orders_rows_past_z_in_plate_order():
    frame = pd.DataFrame({"scene_id": ["a", "b", "c"], "Metadata_Plate": "P", "Metadata_Well": ["AA01", "B01", "Z01"]})
    filled = pm.fill_dilution_series(frame, top=9, factor=3, steps=3, direction="column")
    assert filled["Metadata_Concentration"].tolist() == ["1", "9", "3"]


def test_fill_dilution_series_scene_wise_cycles_in_natural_scene_order():
    frame = pm.template_from_scenes(_scenes(90))
    filled = pm.fill_dilution_series(frame.iloc[::-1], top=10, factor=3, steps=9, direction="scene")
    by_scene = dict(zip(filled["scene_id"], filled["Metadata_Concentration"], strict=True))
    series = pm.dilution_series(10, 3, 9)
    assert [by_scene[s] for s in _scenes(18)] == series * 2
    assert by_scene[_scenes(90)[89]] == series[-1]


def test_fill_dilution_series_fills_only_the_selected_scenes_and_leaves_the_input_alone():
    frame = pm.template_from_scenes(_scenes(4))
    filled = pm.fill_dilution_series(frame, top=4, factor=2, steps=2, direction="scene", scenes=_scenes(4)[2:])
    assert filled["Metadata_Concentration"].tolist()[2:] == ["4", "2"]
    assert filled["Metadata_Concentration"].isna().tolist()[:2] == [True, True]
    assert frame["Metadata_Concentration"].isna().all()


def test_fill_dilution_series_adds_the_concentration_columns_when_absent():
    frame = pd.DataFrame({"scene_id": ["s1", "s2"]})
    filled = pm.fill_dilution_series(frame, top=2, factor=2, steps=2, direction="scene", compound="x")
    assert filled["Metadata_Concentration"].tolist() == ["2", "1"]
    assert filled["Metadata_ConcentrationUnit"].tolist() == ["uM", "uM"]
    assert filled["Metadata_Compound"].tolist() == ["x", "x"]


def test_fill_dilution_series_rejects_a_row_with_the_wrong_number_of_wells():
    plate = _well_map("AB", range(1, 13))
    with pytest.raises(ValueError) as exc:
        pm.fill_dilution_series(plate, top=10, factor=3, steps=9, direction="row")
    assert "row A of plate P has 12" in str(exc.value) and "select 9 wells per row" in str(exc.value)


def test_fill_dilution_series_rejects_layouts_it_cannot_place():
    no_wells = pm.template_from_scenes(_scenes(9))
    with pytest.raises(ValueError, match="no well such as A01"):
        pm.fill_dilution_series(no_wells, top=10, factor=3, steps=9, direction="row")
    with pytest.raises(ValueError, match="select a multiple of 9 scenes"):
        pm.fill_dilution_series(pm.template_from_scenes(_scenes(84)), top=10, factor=3, steps=9, direction="scene")
    with pytest.raises(ValueError, match="not in the plate map"):
        pm.fill_dilution_series(no_wells, top=10, factor=3, steps=1, direction="scene", scenes=["elsewhere_S0"])
    with pytest.raises(ValueError, match="direction must be"):
        pm.fill_dilution_series(no_wells, top=10, factor=3, steps=9, direction="diagonal")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no scene_id column"):
        pm.fill_dilution_series(pd.DataFrame({"x": [1]}), top=10, factor=3, steps=1, direction="scene")
