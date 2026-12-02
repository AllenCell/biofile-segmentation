"""Unit tests for curve-fit exports: results table, points, Prism XY table, figures and the zip bundle."""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bfs2
from bfs2.analytics import curve_fit_export as cfe
from bfs2.analytics.curve_fit_export import (
    FLAG_COLUMNS,
    FitExport,
    build_fit_export,
    dose_response_export,
    export_provenance,
    figures_html,
    points_table,
    prism_xy_csv,
    prism_xy_table,
    results_csv,
    results_table,
    settings_from_request,
)
from bfs2.analytics.curve_fits import CurveFit, FitOptions, fit_groups, fit_models
from bfs2.analytics.dose_response import run_dose_response
from bfs2.types.requests import DoseResponseRequest
from bfs2.types.results import DoseResponseResult

pytestmark = pytest.mark.unit

DOSES_UM = [1e-3 * 3**i for i in range(9)]
CREATED = datetime(2026, 11, 12, 9, 30, 15)
MODELS = ("constant", "hill4", "hill3")


def _falling(dose: float, ec50: float, hill: float = 1.2) -> float:
    return 10.0 + 90.0 / (1.0 + (dose / ec50) ** hill)


def _wells(
    compounds: dict[str, float] | None = None,
    *,
    rising: bool = False,
    flat: bool = False,
    reps: int = 3,
    n_vehicle: int = 4,
    seed: int = 0,
) -> pd.DataFrame:
    """A run_dose_response-style well table: treated wells per compound plus shared vehicle wells."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for compound, ec50 in (compounds or {"A": 0.3, "B": 0.05}).items():
        for i, dose in enumerate(DOSES_UM):
            mean = 100.0 if flat else _falling(dose, ec50)
            if rising:
                mean = 110.0 - mean
            for rep in range(reps):
                rows.append(
                    {
                        "fit_group": compound,
                        "Metadata_Plate": "P1",
                        "Metadata_Well": f"{compound}{i}r{rep}",
                        "dose": dose,
                        "role": "treated",
                        "response": mean + rng.normal(0.0, 3.0),
                    }
                )
        for rep in range(n_vehicle):
            rows.append(
                {
                    "fit_group": compound,
                    "Metadata_Plate": "P1",
                    "Metadata_Well": f"V{rep}",
                    "dose": 0.0,
                    "role": "vehicle",
                    "response": (10.0 if rising else 100.0) + rng.normal(0.0, 3.0),
                }
            )
    return pd.DataFrame(rows)


def _fits(wells: pd.DataFrame, models: tuple[str, ...] = MODELS, **options: object) -> list[CurveFit]:
    opts = FitOptions(dose_unit="uM", **options)  # type: ignore[arg-type]
    return fit_groups(wells, "dose", "response", "fit_group", models, options=opts)


@pytest.fixture(scope="module")
def dr() -> tuple[pd.DataFrame, list[CurveFit]]:
    wells = _wells()
    return wells, _fits(wells)


def _shown(fits: list[CurveFit], group: str) -> CurveFit:
    return next(f for f in fits if f.group == group and f.best)


# --------------------------------------------------------------------------
# Results table
# --------------------------------------------------------------------------


def test_results_table_one_row_per_group_and_model_with_headline_columns(dr) -> None:
    _, fits = dr
    table = results_table(fits, dose_unit="uM")
    assert len(table) == 2 * len(MODELS)
    assert list(table.columns[:5]) == ["group", "model", "label", "best", "ok"]
    expected = {
        "n",
        "n_distinct_x",
        "n_excluded",
        "ec50",
        "ec50_ci_low",
        "ec50_ci_high",
        "pec50",
        "hill",
        "hill_ci_low",
        "hill_ci_high",
        "top_ci_low",
        "bottom_ci_high",
        "r2",
        "aicc",
        "delta_aicc",
        "akaike_weight",
        "p_vs_constant",
        "flags",
        "flag_notes",
        "dose_unit",
        "ec50_kind",
        "log_ec50_se",
        *FLAG_COLUMNS,
    }
    assert expected <= set(table.columns)
    assert list(table["model"]) == list(MODELS) * 2
    assert (table["dose_unit"] == "uM").all()
    assert (table["confidence"] == 0.95).all()
    assert (table["n_excluded"] == 0).all()
    hill_rows = table[table["model"] != "constant"]
    assert (hill_rows["ec50_kind"] == "IC50").all()  # the response falls with dose
    assert (table.loc[table["model"] == "constant", "ec50_kind"] == "").all()
    best_b = table[(table["group"] == "B") & table["best"]].iloc[0]
    assert best_b["ec50"] == pytest.approx(0.05, rel=0.2)
    assert best_b["ec50_ci_low"] < best_b["ec50"] < best_b["ec50_ci_high"]


def test_results_table_gives_hill3_its_fixed_slope_with_a_zero_width_interval(dr) -> None:
    _, fits = dr
    row = results_table(fits).query("model == 'hill3'").iloc[0]
    assert row["hill"] == -1.0
    assert row["hill_ci_low"] == row["hill_ci_high"] == -1.0
    assert row["hill_se"] == 0.0


def test_results_table_without_hill4_still_adds_the_hill3_slope_columns(dr) -> None:
    wells, _ = dr
    table = results_table(_fits(wells, ("constant", "hill3")))
    hill3 = table[table["model"] == "hill3"]
    assert {"hill_se", "hill_ci_low", "hill_ci_high"} <= set(table.columns)
    assert (hill3["hill_ci_low"] == hill3["hill"]).all()


def test_results_table_calls_a_rising_response_an_ec50() -> None:
    table = results_table(_fits(_wells({"A": 0.3}, rising=True)))
    assert set(table.loc[table["model"] != "constant", "ec50_kind"]) == {"EC50"}
    assert (table.loc[table["model"] == "hill4", "hill"] > 0).all()


@pytest.mark.parametrize("hill", [1.0, -1.0])
def test_results_table_names_ic50_by_the_curve_not_a_fixed_slopes_sign(hill: float) -> None:
    """With the slope fixed, a falling response is fitted as bottom > top with hill = +1: still an IC50."""
    wells = _wells({"A": 0.3})
    fits = fit_groups(wells, "dose", "response", "fit_group", ["hill4"], options=FitOptions(fixed={"hill": hill}))
    table = results_table(fits)
    assert table["ok"].all()
    assert (table["ec50_kind"] == "IC50").all()
    rising = fit_groups(
        _wells({"A": 0.3}, rising=True),
        "dose",
        "response",
        "fit_group",
        ["hill4"],
        options=FitOptions(fixed={"hill": hill}),
    )
    assert (results_table(rising)["ec50_kind"] == "EC50").all()


def test_results_table_flat_response_reports_no_dose_effect_and_no_ec50() -> None:
    table = results_table(_fits(_wells({"A": 0.3}, flat=True)))
    hill = table[table["model"].isin(["hill4", "hill3"]) & table["ok"]]
    assert not hill.empty
    assert hill["no_dose_effect"].all()
    assert hill["ec50"].isna().all()
    assert (hill["ec50_kind"] == "").all()
    assert hill["flag_notes"].str.contains("not significantly better than a flat line").all()


def test_results_table_flag_columns_mirror_flag_codes_with_details() -> None:
    fit = CurveFit(model="hill4", group="A", ok=True, flags=["ec50_extrapolated", "param_at_bound:hill"])
    row = results_table([fit]).iloc[0]
    assert row["ec50_extrapolated"]
    assert not row["no_dose_effect"] and not row["ec50_ambiguous"]
    assert row["flags"] == "ec50_extrapolated;param_at_bound:hill"
    assert "outside the tested dose range" in row["flag_notes"]
    assert "Parameter 'hill'" in row["flag_notes"]


def test_results_table_of_non_sigmoid_fits_has_no_ec50_columns() -> None:
    x = np.arange(10.0)
    fits = fit_models(["constant", "linear"], x, 2.0 + 0.5 * x + np.random.default_rng(1).normal(0, 0.1, 10))
    table = results_table(fits)
    assert not {"ec50", "ec50_kind", "dose_unit", "hill"} & set(table.columns)
    assert {"slope", "slope_ci_low", "slope_ci_high", "intercept_se"} <= set(table.columns)
    assert table.loc[table["model"] == "linear", "slope"].iloc[0] == pytest.approx(0.5, abs=0.05)


def test_results_table_of_no_fits_is_empty_with_its_columns() -> None:
    table = results_table([])
    assert table.empty
    assert {"group", "model", "flags", "flag_notes", *FLAG_COLUMNS} <= set(table.columns)


def test_results_csv_round_trips_with_lf_line_endings_and_blank_missing_values(dr) -> None:
    _, fits = dr
    text = results_csv(fits, dose_unit="uM")
    assert "\r\n" not in text
    back = pd.read_csv(io.StringIO(text))
    table = results_table(fits, dose_unit="uM")
    assert list(back.columns) == list(table.columns)
    assert len(back) == len(table)
    assert back.loc[back["model"] == "constant", "ec50"].isna().all()
    np.testing.assert_allclose(back["aicc"], table["aicc"], rtol=1e-12)
    header, first = text.split("\n")[:2]
    assert ",," in first  # the constant row has no EC50: empty cells


# --------------------------------------------------------------------------
# Fitted points
# --------------------------------------------------------------------------


def test_points_table_adds_the_selected_models_fitted_values_and_residuals(dr) -> None:
    wells, fits = dr
    shifted = wells.set_axis(np.arange(100, 100 + len(wells)))  # fits refer to row positions, not labels
    points = points_table(fits, shifted)
    assert list(points.columns) == [*wells.columns, "excluded", "fit_model", "fitted", "residual"]
    assert list(points.index) == list(range(len(wells)))
    np.testing.assert_allclose(points["fitted"] + points["residual"], points["response"], rtol=1e-12)
    for group in ("A", "B"):
        rows = points[points["fit_group"] == group]
        assert set(rows["fit_model"]) == {_shown(fits, group).model}
        np.testing.assert_allclose(rows["residual"], _shown(fits, group).residuals)
    assert not points["excluded"].any()


def test_points_table_marks_the_points_a_fit_left_out(dr) -> None:
    wells, _ = dr
    wells = wells.copy()
    wells.loc[5, "response"] = np.nan
    wells["excluded"] = [None] * len(wells)  # an object column with missing values reads as False
    fits = _fits(wells)
    points = points_table(fits, wells)
    assert points.loc[5, "excluded"]
    assert math.isnan(points.loc[5, "fitted"]) and math.isnan(points.loc[5, "residual"])
    assert points["excluded"].sum() == 1
    assert points.drop(index=5)["fitted"].notna().all()


def test_points_table_logs_and_skips_a_group_whose_rows_no_longer_match(dr, caplog) -> None:
    wells, fits = dr
    reordered = wells.iloc[::-1]
    with caplog.at_level(logging.WARNING, logger=cfe.__name__):
        points = points_table(fits, reordered)
    assert points["fitted"].isna().all()
    assert points["fit_model"].isna().all()
    assert sum("reordered or filtered" in r.getMessage() for r in caplog.records) == 2


def test_points_table_needs_the_group_column_of_grouped_fits(dr) -> None:
    wells, fits = dr
    with pytest.raises(ValueError, match="group column 'compound'"):
        points_table(fits, wells, group="compound")


def test_points_table_names_a_missing_value_column(dr) -> None:
    wells, fits = dr
    with pytest.raises(ValueError, match="Column 'normalised' not found"):
        points_table(fits, wells, y="normalised")


def test_points_table_ungrouped_fit_covers_every_row() -> None:
    wells = _wells({"A": 0.3}).assign(fit_group=None)
    fits = fit_groups(wells, "dose", "response", None, MODELS)
    points = points_table(fits, wells)
    assert points["fitted"].notna().all()
    assert set(points["fit_model"]) == {next(f for f in fits if f.best).model}


def test_points_table_from_the_fits_alone_lists_each_fitted_point(dr) -> None:
    _, fits = dr
    points = points_table(fits, x="conc", y="signal")
    assert list(points.columns) == ["group", "fit_model", "conc", "signal", "fitted", "residual"]
    assert len(points) == sum(_shown(fits, g).n for g in ("A", "B"))
    np.testing.assert_allclose(points["fitted"] + points["residual"], points["signal"], rtol=1e-12)
    assert list(points.loc[points["group"] == "A", "conc"]) == _shown(fits, "A").x_used


def test_points_table_group_without_a_converged_fit_has_no_fitted_values(dr, caplog) -> None:
    wells, _ = dr
    failed = [CurveFit(model="hill4", group="A", message="4PL (Hill) did not converge")]
    with caplog.at_level(logging.INFO, logger=cfe.__name__):
        points = points_table(failed, wells)
        alone = points_table(failed)
    assert points["fitted"].isna().all() and points["fit_model"].isna().all()
    assert alone.empty
    assert any("no model converged for group A" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------
# Prism XY table
# --------------------------------------------------------------------------


def test_prism_xy_table_has_doses_as_rows_and_replicates_as_columns(dr) -> None:
    wells, _ = dr
    table = prism_xy_table(wells, x_label="Concentration (uM)")
    assert table.columns[0] == ("Concentration (uM)", "X")
    np.testing.assert_allclose(table.iloc[:, 0], [0.0, *DOSES_UM])
    assert list(table.columns[1:]) == [(g, f"Y{k}") for g in ("A", "B") for k in range(1, 5)]
    vehicle_a = wells[(wells["fit_group"] == "A") & (wells["dose"] == 0)]["response"]
    np.testing.assert_allclose(table.loc[0, [("A", f"Y{k}") for k in range(1, 5)]], vehicle_a)
    assert table[("A", "Y4")].iloc[1:].isna().all()  # treated doses have three replicates
    assert int(table.iloc[:, 1:].notna().to_numpy().sum()) == len(wells)


def test_prism_xy_table_leaves_out_excluded_points_unless_asked(dr) -> None:
    wells, _ = dr
    marked = wells.assign(excluded=[i == 0 for i in range(len(wells))])
    assert int(prism_xy_table(marked).iloc[:, 1:].notna().to_numpy().sum()) == len(wells) - 1
    kept = prism_xy_table(marked, include_excluded=True)
    assert int(kept.iloc[:, 1:].notna().to_numpy().sum()) == len(wells)


def test_prism_xy_table_without_groups_is_one_data_set_titled_with_the_y_label(dr) -> None:
    wells, _ = dr
    for table in (
        prism_xy_table(wells, group=None, y_label="median volume"),
        prism_xy_table(wells.assign(fit_group=None), y_label="median volume"),
    ):
        assert {name for name, _ in table.columns[1:]} == {"median volume"}
        assert table.shape[1] == 1 + 8  # A and B vehicle wells now share dose 0


def test_prism_xy_table_pads_every_group_to_the_widest_replicate_count() -> None:
    """Regression: A with two replicates and B with three wrote X,A,A,B,B,B; in Prism's three-subcolumn
    table B's first value then landed in A's third subcolumn."""
    points = pd.DataFrame(
        {
            "fit_group": ["A", "A", "B", "B", "B", "A"],
            "dose": [1.0, 1.0, 1.0, 1.0, 1.0, 2.0],
            "response": [10.0, 11.0, 20.0, 21.0, 22.0, 12.0],
        }
    )
    table = prism_xy_table(points)
    assert list(table.columns[1:]) == [(g, f"Y{k}") for g in ("A", "B") for k in (1, 2, 3)]
    np.testing.assert_allclose(table.iloc[0, 1:], [10.0, 11.0, np.nan, 20.0, 21.0, 22.0])
    np.testing.assert_allclose(table.iloc[1, 1:], [12.0, np.nan, np.nan, np.nan, np.nan, np.nan])
    rows = list(csv.reader(io.StringIO(prism_xy_csv(points))))
    assert rows[0] == ["dose", "A", "A", "A", "B", "B", "B"]
    assert rows[1] == ["1.0", "10.0", "11.0", "", "20.0", "21.0", "22.0"]


def test_prism_xy_table_merges_x_values_equal_to_12_significant_digits() -> None:
    points = pd.DataFrame({"dose": [10.0, 10.000000000000002, 1.0, np.nan], "response": [1.0, 2.0, 3.0, 4.0]})
    table = prism_xy_table(points, group=None)
    np.testing.assert_allclose(table.iloc[:, 0], [1.0, 10.0])
    assert table.shape == (2, 3)


def test_prism_xy_csv_repeats_each_group_title_and_leaves_missing_replicates_blank(dr) -> None:
    wells, _ = dr
    renamed = wells.assign(fit_group=wells["fit_group"].map({"A": "A, drug", "B": "B"}))
    text = prism_xy_csv(renamed, x_label="Concentration (uM)")
    assert "\r\n" not in text
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == ["Concentration (uM)", *["A, drug"] * 4, *["B"] * 4]
    assert rows[1][0] == "0.0"
    assert rows[2][4] == ""  # dose 0.001 has no fourth replicate
    assert float(rows[2][1]) == pytest.approx(renamed.iloc[0]["response"], rel=1e-15)


# --------------------------------------------------------------------------
# Figures, settings and provenance
# --------------------------------------------------------------------------


def test_figures_html_inlines_plotly_once_with_fixed_div_ids() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    figures = {
        "Dose <response>": go.Figure(go.Scatter(x=[1, 2], y=[3, 4])),
        "Residuals": {"data": [{"type": "scatter", "x": [1], "y": [0]}], "layout": {"height": 300}},
    }
    page = figures_html(figures, title="Fits & more")
    assert page.startswith("<!DOCTYPE html>")
    assert page.count("plotly.js v") == 1
    assert 'id="figure-1"' in page and 'id="figure-2"' in page
    assert "Dose &lt;response&gt;" in page and "<title>Fits &amp; more</title>" in page
    assert "480px" in page and "300px" in page
    assert page == figures_html(figures, title="Fits & more")


def test_figures_html_cdn_mode_and_argument_errors() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    fig = go.Figure(go.Scatter(x=[1], y=[1]))
    page = figures_html({"A": fig}, plotlyjs="cdn")
    assert "cdn.plot.ly" in page and "plotly.js v" not in page
    with pytest.raises(ValueError, match="plotlyjs mode"):
        figures_html({"A": fig}, plotlyjs="local")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="figures is empty"):
        figures_html({})


def test_export_provenance_records_time_and_versions() -> None:
    prov = export_provenance(CREATED)
    assert prov["created"] == "2026-11-12T09:30:15"
    assert prov["bfs2"] == bfs2.__version__
    assert prov["packages"]["numpy"] == np.__version__
    assert prov["packages"]["pandas"] == pd.__version__
    assert prov["python"] and prov["system"]
    assert datetime.fromisoformat(export_provenance()["created"]).tzinfo is not None


def test_dist_version_of_an_absent_package_says_so() -> None:
    assert cfe._dist_version("bfs2-no-such-package") == "not installed"


def test_settings_from_request_is_strict_json(tmp_path: Path) -> None:
    request = DoseResponseRequest(output_dir=tmp_path, feature="vol", models="constant,hill4")  # type: ignore[arg-type]
    settings = settings_from_request(request)
    assert settings["output_dir"] == str(tmp_path)
    assert settings["models"] == ["constant", "hill4"]
    assert settings["feature"] == "vol" and settings["fixed"] == {}
    json.dumps(settings, allow_nan=False)
    for bad in ({"feature": "vol"}, DoseResponseRequest):
        with pytest.raises(TypeError, match="request dataclass instance"):
            settings_from_request(bad)


def test_jsonable_converts_numpy_paths_sets_and_non_finite_numbers() -> None:
    value = {
        "a": np.float32(1.5),
        "b": np.int64(3),
        "c": math.nan,
        "d": Path("x") / "y",
        "e": {"z", "a"},
        "f": (np.bool_(True), np.array([1.0, np.inf])),
        "g": CREATED,
        "h": FitOptions(seed=3, fixed={"top": 100.0}),
        "i": object,
    }
    out = cfe._jsonable(value)
    assert out["a"] == 1.5 and out["b"] == 3 and out["c"] is None
    assert out["d"] == str(Path("x") / "y")
    assert out["e"] == ["a", "z"]
    assert out["f"] == [True, [1.0, None]]
    assert out["g"] == "2026-11-12T09:30:15"
    assert out["h"]["seed"] == 3 and out["h"]["fixed"] == {"top": 100.0} and out["i"] == str(object)
    json.dumps(out, allow_nan=False)


# --------------------------------------------------------------------------
# Bundle
# --------------------------------------------------------------------------

SETTINGS = {
    "feature": "gpu_volume_um3",
    "readout": "median",
    "aggregation_level": "well",
    "normalization": "percent_of_vehicle",
    "normalize_per_plate": True,
    "models": list(MODELS),
    "confidence": 0.95,
}


def _zip_names(payload: bytes) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        return archive.namelist()


def test_build_fit_export_files_zip_and_settings_round_trip(dr) -> None:
    wells, fits = dr
    export = build_fit_export(fits, wells=wells, settings=SETTINGS, dose_unit="uM", notes=["n1"], created=CREATED)
    names = ["README.txt", "fits.csv", "wells.csv", "prism_xy.csv", "curves.csv", "settings.json"]
    assert list(export.files) == names
    assert export.name == "curve_fits_20261112_093015"
    for data in export.files.values():
        assert b"\r\n" not in data
        data.decode("utf-8")
    payload = export.zip_bytes()
    assert _zip_names(payload) == names
    assert payload == export.zip_bytes()  # deterministic for one export
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert archive.read("fits.csv") == export.files["fits.csv"]
        assert archive.getinfo("fits.csv").date_time == (2026, 11, 12, 9, 30, 14)  # zip stores even seconds
    meta = json.loads(export.files["settings.json"])
    assert meta["settings"] == SETTINGS
    assert meta["export"] == {"name": export.name, "title": "Curve fits", "files": names}
    assert meta["provenance"]["bfs2"] == bfs2.__version__
    assert meta["notes"] == ["n1"]
    fits_csv = pd.read_csv(io.BytesIO(export.files["fits.csv"]))
    assert len(fits_csv) == 6 and (fits_csv["dose_unit"] == "uM").all()
    wells_csv = pd.read_csv(io.BytesIO(export.files["wells.csv"]))
    assert len(wells_csv) == len(wells) and {"excluded", "fitted", "residual"} <= set(wells_csv.columns)


def test_build_fit_export_with_figures_adds_figures_html(dr) -> None:
    go = pytest.importorskip("plotly.graph_objects")
    wells, fits = dr
    export = build_fit_export(fits, wells=wells, figures={"Dose-response": go.Figure()}, created=CREATED)
    assert list(export.files)[-1] == "figures.html"
    assert b"Dose-response" in export.files["figures.html"]
    assert "figures.html" in json.loads(export.files["settings.json"])["export"]["files"]
    assert "Interactive figures (Dose-response)" in export.files["README.txt"].decode()


def test_build_fit_export_without_wells_writes_points_csv(dr) -> None:
    _, fits = dr
    export = build_fit_export(fits, created=CREATED)
    assert list(export.files) == ["README.txt", "fits.csv", "points.csv", "prism_xy.csv", "curves.csv", "settings.json"]
    header = export.files["prism_xy.csv"].decode().split("\n")[0].split(",")
    assert header[0] == "dose" and set(header[1:]) == {"A", "B"}


def test_build_fit_export_of_selection_fits_leaves_out_dose_response_wording() -> None:
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(
        {
            "timepoint": np.tile(np.arange(1.0, 9.0), 2),
            "predicted_class": np.repeat(["interphase", "mitotic"], 8),
        }
    )
    frame["volume"] = 400.0 + 12.0 * frame["timepoint"] + rng.normal(0.0, 3.0, len(frame))
    fits = fit_groups(frame, "timepoint", "volume", "predicted_class", ("constant", "linear"))
    export = build_fit_export(fits, wells=frame, x="timepoint", y="volume", group="predicted_class", created=CREATED)
    readme = export.files["README.txt"].decode()
    assert "EC50" not in readme and "Vehicle wells sit at X = 0" not in readme
    assert "- interphase: linear = Linear, selected; intercept " in readme
    header = export.files["prism_xy.csv"].decode().split("\n")[0]
    assert header == "timepoint,interphase,mitotic"
    wells = pd.read_csv(io.BytesIO(export.files["wells.csv"]))
    assert set(wells["fit_model"]) == {"linear"}


def test_build_fit_export_readme_of_a_flat_response_and_of_no_fits() -> None:
    flat = build_fit_export(_fits(_wells({"A": 0.3}, flat=True), ("hill4",)), created=CREATED)
    assert "no EC50 reported" in flat.files["README.txt"].decode()
    empty = build_fit_export([], settings={"confidence": 0.9}, created=CREATED)
    readme = empty.files["README.txt"].decode()
    assert "No fits." in readme and "Models: none." in readme and "90% confidence intervals" in readme
    assert list(empty.files) == ["README.txt", "fits.csv", "points.csv", "settings.json"]


def test_is_missing_handles_scalars_and_list_like_values() -> None:
    assert cfe._is_missing(None) and cfe._is_missing(np.nan) and cfe._is_missing(pd.NA)
    assert not cfe._is_missing("A") and not cfe._is_missing(0)
    assert not cfe._is_missing([1, 2])  # pd.isna gives an array, which is not a missing scalar


def test_build_fit_export_without_points_has_no_prism_table() -> None:
    export = build_fit_export([CurveFit(model="hill4", group="A", message="did not converge")], created=CREATED)
    assert "prism_xy.csv" not in export.files
    assert "- A: no model converged (did not converge)." in export.files["README.txt"].decode()


def test_build_fit_export_readme_summarises_results_methods_and_provenance(dr) -> None:
    wells, fits = dr
    export = build_fit_export(fits, wells=wells, settings=SETTINGS, dose_unit="uM", notes=["n1"], created=CREATED)
    readme = export.files["README.txt"].decode()
    assert readme.startswith("Curve fits\n==========\n")
    assert "2 group(s), 6 fit(s) (6 converged)" in readme
    for name in export.files:
        assert f"\n{name}" in readme  # every file is described
    best_b = _shown(fits, "B")
    assert f"- B: {best_b.model} = {best_b.label}, selected; IC50 " in readme
    assert "(the response falls with dose)" in readme
    assert "hill -1 (fixed)" in readme  # group A's selected 3PL
    assert "zero_dose_used_as_asymptote" in readme
    assert "Vehicle (dose 0) points were used as the zero-dose plateau" in readme
    assert (
        "the median of gpu_volume_um3 was computed per site (scene) and the site values summarised per well" in readme
    )
    assert "100 x value / median of the vehicle wells. Each plate was normalised" in readme
    assert "hill4 = 4PL (Hill): y = bottom + (top - bottom)" in readme
    assert "95% confidence intervals are Wald intervals" in readme
    assert "lowest AICc" in readme and "when p > 0.05" in readme
    assert "vehicle wells anchor it" in readme
    assert 'feature: "gpu_volume_um3"' in readme
    assert "Notes\n-----\n- n1" in readme
    assert f"BFS2 {bfs2.__version__}; Python " in readme


@pytest.mark.parametrize(
    ("settings", "phrase"),
    [
        ({"ci_method": "bootstrap", "n_bootstrap": 50}, "bootstrap percentile intervals over 50 resamples"),
        ({"robust": True}, "soft-L1 loss"),
        ({"weighting": "relative"}, "relative weights (1/fitted value squared)"),
        ({"weighting": "binomial"}, "binomial weights"),
        ({"weighting": "relative"}, "AICc = n ln(RSS/n) - sum(ln w) + 2K"),
        ({"weighting": "binomial"}, "The weights w come from each model's own fit"),
        ({"weighting": "inverse_variance"}, "AICc = n ln(RSS/n) + 2K"),
        ({"exclude_outliers": True}, "|robust z| > 3"),
        ({"include_zero_dose": False}, "left out of the Hill fits"),
        ({"criterion": "bic"}, "lowest BIC"),
        ({"fixed": {"bottom": 0, "top": 100}}, "Fixed parameters: bottom = 0, top = 100."),
        ({"normalization": "robust_z_vehicle"}, "1.4826 x MAD"),
        ({"normalization": "percent_inhibition"}, "positive controls at 100%"),
        ({"readout": "count", "aggregation_level": "site"}, "object count was computed per site (scene), so each"),
        ({"readout": "fraction_positive"}, "fraction of positive objects"),
    ],
)
def test_build_fit_export_readme_methods_follow_the_settings(dr, settings: dict, phrase: str) -> None:
    wells, fits = dr
    readme = build_fit_export(fits, wells=wells, settings=settings, created=CREATED).files["README.txt"].decode()
    assert phrase in readme


def test_fit_export_write_creates_the_folder_with_the_same_bytes(dr, tmp_path: Path) -> None:
    wells, fits = dr
    export = build_fit_export(fits, wells=wells, created=CREATED)
    out = tmp_path / "visualizations" / "exports" / export.name
    paths = export.write(out)
    assert list(paths) == list(export.files)
    for name, path in paths.items():
        assert path == out / name
        assert path.read_bytes() == export.files[name]


def test_fit_export_zip_of_a_hand_built_export() -> None:
    export = FitExport(name="curve_fits_x", created=CREATED, files={"a.txt": b"one\n"})
    assert _zip_names(export.zip_bytes()) == ["a.txt"]


# --------------------------------------------------------------------------
# Dose-response runs
# --------------------------------------------------------------------------


def _feature_project(root: Path) -> Path:
    """A headless dose-response project: an object table with plate metadata (vehicle = DMSO)."""
    rng = np.random.default_rng(3)
    rows: list[dict[str, object]] = []

    def add(well: str, compound: str, conc: str, mu: float) -> None:
        for site in range(2):
            for obj in range(6):
                rows.append(
                    {
                        "scene_id": f"{well}_s{site}",
                        "object_id": obj,
                        "Metadata_Plate": "P1",
                        "Metadata_Well": well,
                        "Metadata_Compound": compound,
                        "Metadata_Concentration": conc,
                        "Metadata_control_type": "negcon" if compound == "DMSO" else "trt",
                        "gpu_volume_um3": mu + rng.normal(0.0, 4.0),
                    }
                )

    for i, dose in enumerate(DOSES_UM):
        for rep in range(3):
            add(f"A{i}r{rep}", "A", f"{dose * 1000:g} nM", _falling(dose, 0.3))
    for rep in range(4):
        add(f"V{rep}", "DMSO", "DMSO", 100.0)
    features = root / "features"
    features.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(features / "features.csv", index=False)
    return root


def test_dose_response_export_of_a_run(tmp_path: Path) -> None:
    root = _feature_project(tmp_path)
    request = DoseResponseRequest(
        output_dir=root, feature="gpu_volume_um3", normalization="percent_of_vehicle", write_outputs=False
    )
    result = run_dose_response(request)
    assert result.success, result.error_message
    export = dose_response_export(result, request, created=CREATED)
    assert list(export.files) == ["README.txt", "fits.csv", "wells.csv", "prism_xy.csv", "curves.csv", "settings.json"]
    wells = pd.read_csv(io.BytesIO(export.files["wells.csv"]))
    assert result.wells is not None and len(wells) == len(result.wells)
    np.testing.assert_allclose(wells["fitted"] + wells["residual"], wells["response"], rtol=1e-9)
    assert list(wells["excluded"]) == list(result.wells["excluded"])
    assert export.files["prism_xy.csv"].decode().startswith("Concentration (uM),A,A,A,A\n")
    readme = export.files["README.txt"].decode()
    assert readme.startswith("Dose-response: gpu_volume_um3\n")
    assert "percent_of_vehicle" in readme
    meta = json.loads(export.files["settings.json"])
    assert meta["settings"]["feature"] == "gpu_volume_um3"
    assert meta["settings"]["analysis_id"] == result.analysis_id
    fits_csv = pd.read_csv(io.BytesIO(export.files["fits.csv"]))
    best = fits_csv[fits_csv["best"]].iloc[0]
    assert best["dose_unit"] == "uM" and best["ec50_kind"] == "IC50"
    assert best["ec50"] == pytest.approx(0.3, rel=0.25)


def test_dose_response_export_without_a_request_records_the_run_ids(dr) -> None:
    wells, fits = dr
    result = DoseResponseResult(
        analysis_id="an1", run_id="run1", fits=fits, wells=wells, dose_unit=None, warnings=["w1"]
    )
    export = dose_response_export(result, created=CREATED)
    meta = json.loads(export.files["settings.json"])
    assert meta["settings"] == {"analysis_id": "an1", "run_id": "run1"}
    assert meta["notes"] == ["w1"]
    assert meta["export"]["title"] == "Dose-response: response"
    assert export.files["prism_xy.csv"].decode().startswith("Concentration,")
    assert "dose_unit" not in pd.read_csv(io.BytesIO(export.files["fits.csv"])).columns


def test_dose_response_export_refuses_a_failed_run() -> None:
    failed = DoseResponseResult(success=False, error_message="No wells to fit")
    with pytest.raises(ValueError, match="failed dose-response run: No wells to fit"):
        dose_response_export(failed)


def test_curves_table_has_every_converged_curve_with_its_band(dr) -> None:
    _, fits = dr
    table = cfe.curves_table(fits, x="dose")
    converged = [f for f in fits if f.ok and f.x_curve]
    assert len(table) == sum(len(f.x_curve) for f in converged)
    assert list(table.columns) == ["group", "model", "best", "dose", "fitted", "band_low", "band_high"]
    first = converged[0]
    part = table[(table["group"] == first.group) & (table["model"] == first.model)]
    np.testing.assert_allclose(part["dose"], first.x_curve)
    np.testing.assert_allclose(part["fitted"], first.y_curve)
    assert set(table["best"]) <= {True, False}


def test_curves_table_skips_failed_fits_and_blanks_a_missing_band() -> None:
    ok = CurveFit("linear", group="g", ok=True, x_curve=[0.0, 1.0], y_curve=[1.0, 2.0])
    failed = CurveFit("hill4", group="g", ok=False, x_curve=[0.0], y_curve=[1.0])
    table = cfe.curves_table([ok, failed])
    assert len(table) == 2 and table["band_low"].isna().all() and list(table["x"]) == [0.0, 1.0]
    assert cfe.curves_table([]).empty


def test_build_fit_export_writes_the_curves_file(dr) -> None:
    wells, fits = dr
    export = build_fit_export(fits, wells=wells, created=CREATED)
    curves = pd.read_csv(io.BytesIO(export.files["curves.csv"]))
    assert len(curves) == len(cfe.curves_table(fits)) and "curves.csv" in export.files["README.txt"].decode()
