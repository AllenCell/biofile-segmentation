"""Unit tests for dose-response parsing, aggregation, normalisation and fitting (bfs2.analytics.dose_response)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics import dose_response as dr
from bfs2.analytics.curve_fits import DOSE_UNITS
from bfs2.analytics.dose_response import (
    PositiveRule,
    Readout,
    aggregate_wells,
    concentration_unit,
    confounding_check,
    detect_dose_columns,
    dose_axis,
    dose_column_candidates,
    fit_options_for,
    normalize,
    parse_concentration,
    parse_dose_column,
    positive_mask,
    readout_for,
    resolve_positive_rule,
    run_dose_response,
    validate_request,
)
from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources
from bfs2.types.requests import DoseResponseRequest

pytestmark = pytest.mark.unit

# Vehicle + 9 three-fold doses, 1 nM .. 6.561 uM, written in nM as a plate map would.
DOSES_UM = [1e-3 * 3**i for i in range(9)]
TRUE_EC50 = {"A": 0.3, "B": 0.05}


def _response(dose_um: float, ec50: float, hill: float = 1.2) -> float:
    return 10.0 + 90.0 / (1.0 + (dose_um / ec50) ** hill)


def _objects(
    *,
    compounds: dict[str, float] = TRUE_EC50,
    seed: int = 0,
    n_obj: int = 10,
    sites: int = 2,
    reps: int = 3,
    n_vehicle: int = 6,
    sd: float = 5.0,
) -> pd.DataFrame:
    """Object table of an inhibition series: 100 at vehicle falling to 10, two compounds plus DMSO wells."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    def add(well: str, compound: str, conc: str, mu: float) -> None:
        for site in range(sites):
            for obj in range(n_obj):
                rows.append(
                    {
                        "scene_id": f"{well}_s{site}",
                        "object_id": obj,
                        "Metadata_Plate": "P1",
                        "Metadata_Well": well,
                        "Metadata_Site": str(site),
                        "Metadata_Compound": compound,
                        "Metadata_Concentration": conc,
                        "Metadata_control_type": "negcon" if compound == "DMSO" else "trt",
                        "gpu_volume_um3": mu + rng.normal(0.0, sd),
                        "predicted_class": "big" if rng.random() < mu / 110.0 else "small",
                    }
                )

    for compound, ec50 in compounds.items():
        for i, dose in enumerate(DOSES_UM):
            for rep in range(reps):
                add(f"{compound}{i}r{rep}", compound, f"{dose * 1000:g} nM", _response(dose, ec50))
    for rep in range(n_vehicle):
        add(f"V{rep}", "DMSO", "DMSO", 100.0)
    return pd.DataFrame(rows)


def _project(tmp_path: Path, objects: pd.DataFrame, *, csv: bool = False) -> Path:
    features = tmp_path / "features"
    features.mkdir(parents=True, exist_ok=True)
    if csv:
        objects.to_csv(features / "features.csv", index=False)
    else:
        objects.to_parquet(features / "features.parquet", index=False)
    return tmp_path


def _request(tmp_path: Path, **kwargs: object) -> DoseResponseRequest:
    kwargs.setdefault("feature", "gpu_volume_um3")
    return DoseResponseRequest(output_dir=tmp_path, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Concentrations
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        ("10 uM", None, 10.0),
        ("10 µM", None, 10.0),  # MICRO SIGN
        ("10 μM", None, 10.0),  # GREEK SMALL LETTER MU
        ("1e-6 M", None, 1.0),
        ("100nM", None, 0.1),
        ("0.5", "uM", 0.5),
        (0.5, "uM", 0.5),
        ("2 mM", None, 2000.0),
        ("10 umol/L", None, 10.0),
        ("10 nM", "uM", 0.01),  # a unit in the value wins over the unit column
    ],
)
def test_parse_concentration_molar_values_convert_to_um(value: object, unit: str | None, expected: float) -> None:
    parsed = parse_concentration(value, unit)
    assert parsed.value == expected  # exact: 100 nM must equal 0.1 uM, not 0.10000000000000002
    assert parsed.unit == "uM"
    assert parsed.family == "molar"
    assert parsed.vehicle is False


def test_parse_concentration_vehicle_names_and_zero_are_dose_zero() -> None:
    for cell in ("DMSO", "dmso", "Vehicle", "0", 0, "0 uM"):
        parsed = parse_concentration(cell)
        assert parsed.value == 0.0
        assert parsed.vehicle is True


def test_parse_concentration_blank_is_nan_not_vehicle() -> None:
    for cell in (None, float("nan"), pd.NA, "", "  ", "n/a"):
        parsed = parse_concentration(cell)
        assert math.isnan(parsed.value)
        assert parsed.vehicle is False


def test_parse_concentration_mass_and_percent_are_their_own_families() -> None:
    mass = parse_concentration("5 mg/mL")
    assert (mass.value, mass.unit, mass.family) == (5000.0, "ug/mL", "mass")
    pct = parse_concentration("0.1 % v/v")
    assert (pct.value, pct.unit, pct.family) == (0.1, "%", "percent")
    assert parse_concentration("3", unit="ng/mL").value == 0.003


def test_parse_concentration_converts_to_requested_unit() -> None:
    assert parse_concentration("1 uM", to="nM") == (1000.0, "nM", "molar", False)


def test_parse_concentration_bare_number_without_unit_is_unitless() -> None:
    assert parse_concentration("2.5") == (2.5, None, None, False)


@pytest.mark.parametrize(
    ("value", "unit", "to", "match"),
    [
        ("ten uM", None, None, "Cannot read 'ten uM'"),
        ("-1 uM", None, None, "non-negative"),
        ("10 furlongs", None, None, "Unknown concentration unit 'furlongs'"),
        ("5 mg/mL", None, "uM", "choose a mass display unit"),
        (True, None, None, "Cannot read True"),
    ],
)
def test_parse_concentration_invalid_input_raises(value: object, unit: str | None, to: str | None, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_concentration(value, unit, to=to)


def test_concentration_unit_canonical_names_cover_curve_fit_molar_units() -> None:
    assert concentration_unit(" µmol / L ").name == "uM"
    assert concentration_unit("UG/ML").name == "ug/mL"
    molar = {concentration_unit(u).name for u in DOSE_UNITS}
    assert molar == set(DOSE_UNITS)  # pEC50 needs every molar name curve_fits knows


def test_parse_dose_column_mixed_families_raise_naming_both_units() -> None:
    with pytest.raises(ValueError) as info:
        parse_dose_column(pd.Series(["10 uM", "5 mg/mL", "DMSO"], name="Metadata_Concentration"))
    message = str(info.value)
    assert "Metadata_Concentration" in message
    assert "uM" in message and "mg/mL" in message


def test_parse_dose_column_units_and_bare_numbers_raise() -> None:
    with pytest.raises(ValueError, match="bare numbers"):
        parse_dose_column(["10 uM", "5"], column="conc")


def test_parse_dose_column_unit_column_and_display_unit() -> None:
    parsed = parse_dose_column(pd.Series([0.5, 0, "DMSO", None]), pd.Series(["uM", "uM", None, None]), to="nM")
    assert parsed.unit == "nM"
    assert parsed.family == "molar"
    np.testing.assert_array_equal(parsed.doses[:3], [500.0, 0.0, 0.0])
    assert math.isnan(parsed.doses[3])


def test_parse_dose_column_display_unit_needs_a_unit_for_bare_numbers() -> None:
    with pytest.raises(ValueError, match="Set dose_unit"):
        parse_dose_column(["1", "3"], to="nM")
    with pytest.raises(ValueError, match="choose a molar unit"):
        parse_dose_column(["1 uM"], to="ug/mL")
    with pytest.raises(ValueError, match="one value per dose"):
        parse_dose_column(["1", "3"], ["uM"])


def test_parse_dose_column_parses_each_distinct_value_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[object, ...]] = []
    real = dr.parse_concentration

    def counting(*args: object, **kwargs: object) -> dr.Concentration:
        calls.append(args)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(dr, "parse_concentration", counting)
    parsed = parse_dose_column(["1 uM", "3 uM", "DMSO"] * 1000)
    assert len(calls) == 3
    assert parsed.doses.size == 3000


def test_dose_column_candidates_skip_unit_and_plain_feature_columns() -> None:
    columns = ["Metadata_Concentration", "Metadata_ConcentrationUnit", "dose_um", "gpu_volume_um3", "Metadata_Well"]
    assert dose_column_candidates(columns) == ["Metadata_Concentration", "dose_um", "Metadata_Well"]


def test_detect_dose_columns_on_a_mixed_frame() -> None:
    frame = pd.DataFrame(
        {
            "Metadata_Plate": ["0012345", "0012346", "0012345", "0012346"],
            "Metadata_Well": ["A01", "A02", "B01", "B02"],
            "Metadata_Site": ["1", "2", "1", "2"],
            "Metadata_Treatment": ["1 uM", "3 uM", "DMSO", "10 uM"],
            "Metadata_Concentration": ["0", "1", "3", "10"],
            "Metadata_ConcentrationUnit": ["uM"] * 4,
            "Metadata_Mixed": ["1 uM", "5 mg/mL", "DMSO", "DMSO"],
            "dose_um": [0.0, 1.0, 3.0, 10.0],
            "gpu_volume_um3": [1.0, 2.0, 3.0, 4.0],
            "conc_flat": ["1 uM"] * 4,
        }
    )
    # Named doses first; the unit-bearing Metadata_Treatment after; barcodes, sites, wells, units,
    # mixed families, plain features and a single-level column never.
    assert detect_dose_columns(frame) == ["Metadata_Concentration", "dose_um", "Metadata_Treatment"]
    distinct = {"Metadata_Concentration": ["0.1", "1"], "Metadata_Site": ["1", "2"]}
    assert detect_dose_columns(distinct) == ["Metadata_Concentration"]


# --------------------------------------------------------------------------
# Readouts and aggregation
# --------------------------------------------------------------------------


def _two_site_well() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scene_id": ["s1", "s1", "s1", "s2", "s2", "s3"],
            "Metadata_Plate": ["P1"] * 6,
            "Metadata_Well": ["A01"] * 5 + ["A02"],
            "Metadata_Site": ["1", "1", "1", "2", "2", "1"],
            "Metadata_Compound": ["X"] * 6,
            "dose": ["1 uM"] * 5 + [None],
            "feat": [1.0, 2.0, 9.0, 10.0, 20.0, np.nan],
            "predicted_class": ["m", "i", "m", "i", None, "m"],
        }
    )


def test_aggregate_wells_median_of_site_medians_with_counts() -> None:
    wells = aggregate_wells(_two_site_well(), Readout("median", "feat"), keys=["dose"])
    a01 = wells.set_index("Metadata_Well").loc["A01"]
    assert a01["value"] == pytest.approx(np.median([2.0, 15.0]))  # site medians 2 and 15
    assert a01["n_objects"] == 5
    assert a01["n_sites"] == 2
    assert a01["sd"] == pytest.approx(np.std([2.0, 15.0], ddof=1))
    assert "Metadata_Site" not in wells.columns  # varies within the well
    assert wells["Metadata_Compound"].tolist() == ["X"]  # A02's only object has no feature value


def test_aggregate_wells_keeps_a_well_whose_key_is_blank() -> None:
    wells = aggregate_wells(_two_site_well(), Readout("count"), keys=["dose"])
    assert sorted(wells["Metadata_Well"]) == ["A01", "A02"]
    a02 = wells.set_index("Metadata_Well").loc["A02"]
    assert pd.isna(a02["dose"])
    assert a02["value"] == 1.0


@pytest.mark.parametrize(("statistic", "expected"), [("mean", np.mean([4.0, 15.0])), ("sum", 42.0), ("count", 5.0)])
def test_aggregate_wells_mean_sum_count(statistic: str, expected: float) -> None:
    readout = Readout(statistic, "feat" if statistic != "count" else None)  # type: ignore[arg-type]
    wells = aggregate_wells(_two_site_well(), readout).set_index("Metadata_Well")
    assert wells.loc["A01", "value"] == pytest.approx(expected)


def test_aggregate_wells_counted_objects_keep_a_site_with_none_of_them_at_zero() -> None:
    frame = _two_site_well()
    counted = (frame["predicted_class"] == "m").to_numpy(dtype=bool)
    wells = aggregate_wells(frame, Readout("count"), counted=counted).set_index("Metadata_Well")
    # A01: s1 holds two "m" objects and s2 none, so its sites count 2 and 0; A02's one object is an "m".
    assert wells.loc["A01", "value"] == 2.0 and wells.loc["A01", "n_sites"] == 2
    assert wells.loc["A01", "n_objects"] == 2 and wells.loc["A01", "sd"] == pytest.approx(np.std([2, 0], ddof=1))
    assert wells.loc["A02", "value"] == 1.0
    sites = aggregate_wells(frame, Readout("count"), counted=~counted, level="site").set_index("scene_id")
    assert sites["value"].to_dict() == {"s1": 1.0, "s2": 2.0, "s3": 0.0}


def test_aggregate_wells_site_level_and_missing_well_column() -> None:
    sites = aggregate_wells(_two_site_well(), Readout("median", "feat"), level="site")
    assert sites["scene_id"].tolist() == ["s1", "s2"]
    assert sites["n_sites"].tolist() == [1, 1]
    no_well = aggregate_wells(_two_site_well().drop(columns=["Metadata_Well"]), Readout("median", "feat"))
    assert no_well["scene_id"].tolist() == ["s1", "s2"]


def test_aggregate_wells_fraction_positive_by_class_is_pooled() -> None:
    readout = Readout("fraction_positive", positive=PositiveRule("predicted_class", "class", "m"))
    wells = aggregate_wells(_two_site_well(), readout).set_index("Metadata_Well")
    # A01: s1 has m, i, m; s2 has i and an unclassified object (left out): 2 of 4 objects.
    assert wells.loc["A01", "value"] == pytest.approx(0.5)
    assert wells.loc["A01", "n_objects"] == 4
    assert wells.loc["A01", "n_positive"] == 2
    assert wells.loc["A02", "value"] == 1.0


def test_aggregate_wells_fraction_positive_by_threshold() -> None:
    readout = Readout("fraction_positive", positive=PositiveRule("feat", "threshold", 5.0))
    wells = aggregate_wells(_two_site_well(), readout).set_index("Metadata_Well")
    assert wells.loc["A01", "value"] == pytest.approx(3 / 5)


def test_aggregate_wells_rejects_missing_columns_and_bad_level() -> None:
    with pytest.raises(ValueError, match="feature='nope' not found"):
        aggregate_wells(_two_site_well(), Readout("median", "nope"))
    with pytest.raises(ValueError, match="aggregation_level='plate'"):
        aggregate_wells(_two_site_well(), Readout("median", "feat"), level="plate")  # type: ignore[arg-type]


def test_positive_mask_marks_missing_values_nan_and_honours_direction() -> None:
    objects = pd.DataFrame({"x": [1.0, 5.0, np.nan], "c": ["a", "b", None]})
    np.testing.assert_array_equal(positive_mask(objects, PositiveRule("x", "threshold", 2.0)), [0.0, 1.0, np.nan])
    below = positive_mask(objects, PositiveRule("x", "threshold", 2.0, above=False))
    np.testing.assert_array_equal(below, [1.0, 0.0, np.nan])
    np.testing.assert_array_equal(positive_mask(objects, PositiveRule("c", "class", "b")), [0.0, 1.0, np.nan])
    with pytest.raises(ValueError, match="resolve_positive_rule"):
        positive_mask(objects, PositiveRule("x", "vehicle_percentile", 95))


def test_resolve_positive_rule_uses_the_vehicle_95th_percentile() -> None:
    objects = pd.DataFrame({"x": np.arange(200, dtype=float)})
    vehicle = np.arange(200) < 100  # vehicle objects hold 0..99
    rule = resolve_positive_rule(PositiveRule("x", "vehicle_percentile", 95), objects, vehicle)
    assert rule.kind == "threshold"
    assert rule.value == pytest.approx(np.percentile(np.arange(100.0), 95))
    fixed = PositiveRule("x", "threshold", 3.0)
    assert resolve_positive_rule(fixed, objects, vehicle) is fixed
    with pytest.raises(ValueError, match="needs vehicle objects"):
        resolve_positive_rule(PositiveRule("x", "vehicle_percentile", 95), objects, np.zeros(200, dtype=bool))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"column": "c", "kind": "class", "value": " "}, "label that counts as positive"),
        ({"column": "x", "kind": "threshold", "value": "high"}, "needs a number"),
        ({"column": "x", "kind": "threshold", "value": float("inf")}, "finite"),
        ({"column": "x", "kind": "vehicle_percentile", "value": 100}, "between 0 and 100"),
        ({"column": "x", "kind": "quantile", "value": 1}, "positive_kind='quantile'"),
        ({"column": "", "kind": "class", "value": "m"}, "needs a column"),
    ],
)
def test_positive_rule_validation(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PositiveRule(**kwargs)  # type: ignore[arg-type]


def test_readout_validation() -> None:
    with pytest.raises(ValueError, match="summarises an object feature"):
        Readout("median")
    with pytest.raises(ValueError, match="needs a positive rule"):
        Readout("fraction_positive")
    with pytest.raises(ValueError, match="readout='mode'"):
        Readout("mode", "feat")  # type: ignore[arg-type]
    assert Readout("count").feature is None


# --------------------------------------------------------------------------
# Normalisation, confounding, axis
# --------------------------------------------------------------------------


def _plate_wells() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Metadata_Plate": ["P1"] * 5 + ["P2"] * 5,
            "role": ["vehicle", "vehicle", "vehicle", "poscon", "treated"] * 2,
            "value": [100.0, 110.0, 90.0, 20.0, 60.0, 200.0, 220.0, 180.0, 40.0, 120.0],
            "sd": [1.0] * 10,
        }
    )


def test_normalize_percent_of_vehicle_per_plate_uses_each_plates_vehicle() -> None:
    out = normalize(_plate_wells(), "percent_of_vehicle")
    vehicle = out[out["role"] == "vehicle"]
    assert vehicle.groupby("Metadata_Plate")["response"].median().tolist() == [100.0, 100.0]
    treated = out[out["role"] == "treated"]["response"].tolist()
    assert treated == pytest.approx([60.0, 60.0])  # 60/100 and 120/200
    assert out["response_sd"].tolist()[:5] == pytest.approx([1.0] * 5)
    pooled = normalize(_plate_wells(), "percent_of_vehicle", plate=None)
    assert pooled.loc[4, "response"] == pytest.approx(
        100 * 60 / np.median(_plate_wells()["value"][_plate_wells()["role"] == "vehicle"])
    )


def test_normalize_percent_inhibition_puts_vehicle_at_0_and_poscon_at_100() -> None:
    out = normalize(_plate_wells(), "percent_inhibition")
    assert out.loc[out["role"] == "poscon", "response"].tolist() == pytest.approx([100.0, 100.0])
    vehicle = out[out["role"] == "vehicle"]
    assert vehicle.groupby("Metadata_Plate")["response"].median().tolist() == pytest.approx([0.0, 0.0])
    assert out.loc[4, "response"] == pytest.approx(100 * (100 - 60) / (100 - 20))
    assert out.loc[4, "response_sd"] == pytest.approx(100 / 80)


def test_normalize_robust_z_vehicle_median_is_zero() -> None:
    out = normalize(_plate_wells(), "robust_z_vehicle")
    vehicle = out[out["role"] == "vehicle"]
    assert vehicle.groupby("Metadata_Plate")["response"].median().tolist() == pytest.approx([0.0, 0.0])
    assert out.loc[4, "response"] == pytest.approx((60 - 100) / (1.4826 * 10))


def test_normalize_none_copies_the_value() -> None:
    out = normalize(_plate_wells(), "none")
    assert out["response"].tolist() == _plate_wells()["value"].tolist()


@pytest.mark.parametrize(
    ("method", "edit", "match"),
    [
        ("percent_of_vehicle", {"role": ["treated"] * 10}, "on plate 'P1'"),
        (
            "percent_inhibition",
            {"role": ["vehicle", "vehicle", "vehicle", "treated", "treated"] * 2},
            "positive-control",
        ),
        ("percent_of_vehicle", {"value": [0.0] * 10}, "vehicle median is 0"),
        ("robust_z_vehicle", {"value": [100.0] * 10}, "MAD = 0"),
        ("percent_inhibition", {"value": [50.0] * 10}, "assay window is zero"),
    ],
)
def test_normalize_refuses_without_the_controls_it_needs(
    method: str, edit: dict[str, list[object]], match: str
) -> None:
    wells = _plate_wells().assign(**edit)
    with pytest.raises(ValueError, match=match):
        normalize(wells, method)  # type: ignore[arg-type]


def test_confounding_check_flags_dose_nested_in_session_and_passes_balanced_design() -> None:
    doses = np.repeat([1.0, 3.0, 10.0, 30.0], 5)
    laser = pd.DataFrame(
        {"dose": np.r_[0.0, 0.0, doses], "project": ["s1", "s4"] + [f"s{int(i)}" for i in np.repeat([1, 2, 3, 4], 5)]}
    )
    assert confounding_check(laser) == ["project"]
    balanced = pd.DataFrame({"dose": np.tile([1.0, 3.0, 10.0], 2), "Metadata_Plate": ["P1"] * 3 + ["P2"] * 3})
    assert confounding_check(balanced) == []
    one_plate = balanced.assign(Metadata_Plate="P1")
    assert confounding_check(one_plate) == []


def test_dose_axis_places_vehicle_one_dilution_step_below_the_lowest_dose() -> None:
    axis = dose_axis([0.0] + DOSES_UM, "uM")
    assert axis.step == pytest.approx(3.0)
    assert axis.vehicle_x == pytest.approx(DOSES_UM[0] / 3)
    assert axis.vehicle_x < axis.break_x < DOSES_UM[0]
    assert axis.ticktext[0] == "vehicle"
    assert axis.tickvals[0] == axis.vehicle_x
    assert axis.ticktext[1:] == ["0.001", "0.01", "0.1", "1"]
    assert axis.title == "Concentration (µM)"
    assert axis.range_log10[0] < math.log10(axis.vehicle_x)


def test_dose_axis_without_vehicle_or_with_a_single_dose() -> None:
    axis = dose_axis([0.5, 5.0], "%", label="DMSO")
    assert axis.vehicle_x is None and "vehicle" not in axis.ticktext
    assert axis.title == "DMSO (%)"
    single = dose_axis([0.0, 2.0])
    assert single.step == 10.0
    assert single.vehicle_x == pytest.approx(0.2)
    assert single.title == "Concentration"
    with pytest.raises(ValueError, match="at least one dose above 0"):
        dose_axis([0.0, float("nan")])


# --------------------------------------------------------------------------
# Request plumbing
# --------------------------------------------------------------------------


def test_readout_for_defaults_the_positive_column(tmp_path: Path) -> None:
    by_class = readout_for(_request(tmp_path, readout="fraction_positive", positive_value="big"))
    assert by_class.positive == PositiveRule("predicted_class", "class", "big")
    by_threshold = readout_for(
        _request(tmp_path, readout="fraction_positive", positive_kind="threshold", positive_value="50")
    )
    assert by_threshold.positive == PositiveRule("gpu_volume_um3", "threshold", 50.0)
    assert readout_for(_request(tmp_path)).positive is None


def test_fit_options_for_enables_pec50_only_for_molar_units(tmp_path: Path) -> None:
    request = _request(tmp_path, fixed={"top": 100.0}, ci_method="bootstrap", n_bootstrap=50)
    options = fit_options_for(request, "uM")
    assert options.dose_unit == "uM"
    assert dict(options.fixed) == {"top": 100.0}
    assert options.ci_method == "bootstrap" and options.n_bootstrap == 50
    assert fit_options_for(request, "ug/mL").dose_unit is None


def test_validate_request_reports_units_and_models(tmp_path: Path) -> None:
    request = _request(tmp_path)
    validate_request(request)
    request.display_unit = "furlongs"
    with pytest.raises(ValueError, match="display_unit: Unknown concentration unit"):
        validate_request(request)
    request.display_unit = None
    request.models = ()
    with pytest.raises(ValueError, match="models is empty"):
        validate_request(request)


# --------------------------------------------------------------------------
# run_dose_response
# --------------------------------------------------------------------------


def test_run_dose_response_recovers_ec50_per_compound(tmp_path: Path) -> None:
    root = _project(tmp_path, _objects())
    result = run_dose_response(_request(root, normalization="percent_of_vehicle"))
    assert result.success, result.error_message
    assert result.n_groups == 2
    assert result.n_wells == 2 * 9 * 3 + 6
    assert result.dose_unit == "uM"
    assert {f.group for f in result.fits} == {"A", "B"}
    for compound, ec50 in TRUE_EC50.items():
        best = next(f for f in result.fits if f.group == compound and f.best)
        assert best.model in ("hill4", "hill3")
        assert best.derived["ec50"] == pytest.approx(ec50, rel=0.15)
        assert "pec50" in best.derived
        assert "zero_dose_used_as_asymptote" in best.flags
    # The six DMSO wells anchor both compounds, and the readout was normalised to vehicle = 100%.
    wells = result.wells
    assert wells is not None
    vehicle = wells[wells["role"] == "vehicle"]
    assert vehicle.groupby("fit_group").size().to_dict() == {"A": 6, "B": 6}
    assert vehicle["response"].median() == pytest.approx(100.0)
    assert not wells["excluded"].any()
    assert "zero_dose_used_as_asymptote" in result.flags
    assert "confounded_with_batch" not in result.flags


def test_run_dose_response_writes_lf_csvs_and_serialises(tmp_path: Path) -> None:
    root = _project(tmp_path, _objects(compounds={"A": 0.3}))
    result = run_dose_response(_request(root))
    assert result.success, result.error_message
    assert result.output_dir == root / "dose_response"
    assert result.wells_path is not None and result.fits_path is not None
    for path in (result.wells_path, result.fits_path):
        assert b"\r\n" not in path.read_bytes()
    fits = pd.read_csv(result.fits_path)
    assert set(fits["model"]) == {"constant", "hill4", "hill3"}
    wells = pd.read_csv(result.wells_path)
    assert list(wells.columns[:4]) == ["fit_group", "Metadata_Plate", "Metadata_Well", "Metadata_Compound"]
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["n_groups"] == 1 and len(payload["fits"]) == 3
    assert result.started_at and result.duration_seconds > 0


def test_run_dose_response_without_effect_reports_no_dose_effect_and_no_ec50(tmp_path: Path) -> None:
    objects = _objects(compounds={"A": 1e6})  # EC50 far above every dose: the response is flat
    result = run_dose_response(_request(_project(tmp_path, objects), write_outputs=False))
    assert result.success, result.error_message
    hill = [f for f in result.fits if f.model in ("hill4", "hill3") and f.ok]
    assert hill
    for fit in hill:
        assert "no_dose_effect" in fit.flags
        assert math.isnan(fit.derived["ec50"])
    assert result.wells_path is None


def test_run_dose_response_flags_dose_confounded_with_batch(tmp_path: Path) -> None:
    objects = _objects(compounds={"A": 0.3}, n_vehicle=0)
    level = {f"{d * 1000:g} nM": f"session{i % 3}" for i, d in enumerate(DOSES_UM)}
    objects["project"] = objects["Metadata_Concentration"].map(level)
    result = run_dose_response(_request(_project(tmp_path, objects), write_outputs=False))
    assert result.success, result.error_message
    assert all("confounded_with_batch" in f.flags for f in result.fits)
    assert "confounded_with_batch" in result.flags
    assert any("project" in w for w in result.warnings)


def test_run_dose_response_percent_inhibition_excludes_positive_controls_from_the_fit(tmp_path: Path) -> None:
    objects = _objects(compounds={"A": 0.3})
    poscon = objects[objects["Metadata_Compound"] == "DMSO"].assign(
        Metadata_Well=lambda f: "P" + f["Metadata_Well"],
        scene_id=lambda f: "P" + f["scene_id"],
        Metadata_Compound="Staurosporine",
        Metadata_Concentration="10 uM",
        Metadata_control_type="poscon",
        gpu_volume_um3=lambda f: f["gpu_volume_um3"] - 90.0,
    )
    root = _project(tmp_path, pd.concat([objects, poscon], ignore_index=True))
    result = run_dose_response(_request(root, normalization="percent_inhibition", write_outputs=False))
    assert result.success, result.error_message
    assert result.n_groups == 1
    wells = result.wells
    assert wells is not None and "poscon" not in set(wells["role"])
    assert wells.loc[wells["role"] == "vehicle", "response"].median() == pytest.approx(0.0)
    assert any("positive-control" in w for w in result.warnings)
    best = next(f for f in result.fits if f.best)
    assert best.derived["ec50"] == pytest.approx(0.3, rel=0.15)


def test_run_dose_response_joins_the_plate_map_sidecar(tmp_path: Path) -> None:
    objects = _objects(compounds={"A": 0.3})
    plate_cols = [c for c in objects.columns if c.startswith("Metadata_") and c != "Metadata_Site"]
    plate_map = objects[["scene_id", *plate_cols]].drop_duplicates("scene_id")
    features = objects.drop(columns=plate_cols).assign(Metadata_Compound="stale")
    root = _project(tmp_path, features)
    (root / ".data_viewer").mkdir()
    plate_map.to_csv(root / ".data_viewer" / "plate_map.csv", index=False)
    result = run_dose_response(_request(root, write_outputs=False))
    assert result.success, result.error_message
    assert {f.group for f in result.fits} == {"A"}  # the plate map wins over the stale column
    assert result.n_wells == 9 * 3 + 6


def test_run_dose_response_plate_map_errors_name_the_file(tmp_path: Path) -> None:
    root = _project(tmp_path, _objects(compounds={"A": 0.3}))
    bad = tmp_path / "map.csv"
    pd.DataFrame({"scene_id": ["x", "x"], "Metadata_Compound": ["A", "B"]}).to_csv(bad, index=False)
    result = run_dose_response(_request(root, plate_map=bad))
    assert not result.success
    assert "more than once" in result.error_message and "map.csv" in result.error_message
    pd.DataFrame({"well": ["A01"]}).to_csv(bad, index=False)
    assert "no 'scene_id' column" in run_dose_response(_request(root, plate_map=bad)).error_message
    pd.DataFrame({"scene_id": ["x", None], "Metadata_Compound": ["A", "B"]}).to_csv(bad, index=False)
    assert "no scene_id" in run_dose_response(_request(root, plate_map=bad)).error_message
    missing = run_dose_response(_request(root, plate_map=tmp_path / "absent.csv"))
    assert "does not exist" in missing.error_message


def test_run_dose_response_partial_plate_map_is_reported(tmp_path: Path) -> None:
    objects = _objects(compounds={"A": 0.3})
    plate_map = objects[["scene_id", "Metadata_Compound"]].drop_duplicates("scene_id").iloc[2:]
    root = _project(tmp_path, objects.drop(columns=["Metadata_Compound"]))
    plate_map.to_csv(tmp_path / "map.csv", index=False)
    result = run_dose_response(_request(root, plate_map=tmp_path / "map.csv", write_outputs=False))
    assert result.success, result.error_message
    assert any("not in the plate map" in w for w in result.warnings)


def test_run_dose_response_reads_csv_tables_and_filters_classes(tmp_path: Path) -> None:
    objects = _objects(compounds={"A": 0.3})
    root = _project(tmp_path, objects, csv=True)
    everything = run_dose_response(_request(root, readout="count", write_outputs=False))
    big_only = run_dose_response(_request(root, readout="count", classes=("big",), write_outputs=False))
    assert everything.success and big_only.success, (everything.error_message, big_only.error_message)
    assert everything.wells is not None and big_only.wells is not None
    assert big_only.wells["n_objects"].sum() < everything.wells["n_objects"].sum()


def test_run_dose_response_count_of_a_class_keeps_wells_without_it_at_zero(tmp_path: Path) -> None:
    """Regression: the class filter dropped every row of a well with no object of the class, so the
    count readout lost exactly the wells the drug emptied (here the top doses) instead of fitting 0."""
    objects = _objects(compounds={"A": 0.3})
    top = objects["Metadata_Concentration"] == f"{DOSES_UM[-1] * 1000:g} nM"
    objects.loc[top, "predicted_class"] = "small"
    root = _project(tmp_path, objects)
    result = run_dose_response(_request(root, readout="count", classes=("big",), write_outputs=False))
    assert result.success, result.error_message
    wells = result.wells
    assert wells is not None and result.n_wells == 9 * 3 + 6
    emptied = wells[wells["dose"] == wells["dose"].max()]
    assert len(emptied) == 3
    assert (emptied["value"] == 0).all() and (emptied["n_objects"] == 0).all() and (emptied["n_sites"] == 2).all()


def test_run_dose_response_fraction_positive_with_vehicle_percentile_and_binomial_weights(tmp_path: Path) -> None:
    root = _project(tmp_path, _objects(compounds={"A": 0.3}))
    request = _request(
        root,
        readout="fraction_positive",
        positive_kind="vehicle_percentile",
        positive_value=95,
        positive_above=False,
        weighting="binomial",
        write_outputs=False,
    )
    result = run_dose_response(request)
    assert result.success, result.error_message
    wells = result.wells
    assert wells is not None
    vehicle_fraction = wells.loc[wells["role"] == "vehicle", "value"].mean()
    assert vehicle_fraction > 0.85  # 95% of vehicle objects fall below their own 95th percentile
    assert wells.loc[wells["dose"] == wells["dose"].max(), "value"].mean() == pytest.approx(1.0)
    assert any(f.ok for f in result.fits if f.model == "hill4")


def test_run_dose_response_inverse_variance_weights_use_site_spread(tmp_path: Path) -> None:
    root = _project(tmp_path, _objects(compounds={"A": 0.3}))
    result = run_dose_response(_request(root, weighting="inverse_variance", write_outputs=False))
    assert result.success, result.error_message
    wells = result.wells
    assert wells is not None
    expected = wells["n_sites"] / wells["response_sd"] ** 2
    np.testing.assert_allclose(wells["weight"], expected)


@pytest.mark.parametrize("source", ["table", "store"])
def test_run_dose_response_inverse_variance_fits_the_wells_a_count_empties(tmp_path: Path, source: str) -> None:
    """Regression (W5-05): a well counting 0 at every site has sd 0, so its inverse-variance weight was
    NaN and the fit dropped it silently: the top-dose wells the count mask keeps never reached the curve."""
    objects = _objects(compounds={"A": 0.3})
    top = objects["Metadata_Concentration"] == f"{DOSES_UM[-1] * 1000:g} nM"
    objects.loc[top, "predicted_class"] = "small"
    root = _classified_project(tmp_path, objects)
    request = _request(root, readout="count", classes=("big",), weighting="inverse_variance", write_outputs=False)
    if source == "store":
        store = TrackDataStore(discover_sources(root), use_cache=False)
        try:
            result = run_dose_response(request, store, spec=FilterSpec())
        finally:
            store.close()
    else:
        result = run_dose_response(request)
    assert result.success, result.error_message
    wells = result.wells
    assert wells is not None
    agree = wells["response_sd"].eq(0).to_numpy(dtype=bool)
    emptied = wells["value"].eq(0).to_numpy(dtype=bool)
    assert emptied.sum() == 3 and agree[emptied].all()
    spread = wells.loc[wells["response_sd"] > 0, "weight"]
    assert (wells.loc[agree, "weight"] == spread.median()).all()  # one group: its median
    assert not wells.loc[emptied, "excluded"].any()
    best = next(f for f in result.fits if f.best)
    assert best.n == len(wells) and 0.0 in best.y_used
    assert any(f"{agree.sum()} well(s) have the same value at every site" in w for w in result.warnings)


def test_weight_column_takes_the_median_of_each_group_and_names_the_wells_it_cannot_weigh(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "fit_group": ["A", "A", "A", "B", "B", "B", "B"],
            "__well_row__": [0, 1, 2, 3, 4, 5, 6],
            "n_sites": [2, 2, 2, 2, 2, 2, 1],
            "response": [1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 3.0],
            "response_sd": [1.0, 0.5, 0.0, 2.0, 0.25, 0.0, np.nan],
        }
    )
    notes: list[str] = []
    request = _request(tmp_path, readout="median", weighting="inverse_variance")
    assert dr._weight_column(frame, request, True, notes) == "weight"
    np.testing.assert_allclose(frame["weight"], [2.0, 8.0, 5.0, 0.5, 32.0, 16.25, np.nan])
    assert notes[0].startswith("2 well(s) have the same value at every site")
    assert notes[1].startswith("1 well(s) have no spread to weight by")
    assert dr._weight_column(frame, _request(tmp_path, weighting="none"), True, notes) is None
    assert dr._weight_column(frame, _request(tmp_path, weighting="binomial"), True, notes) == "n_objects"
    assert len(notes) == 2


def test_weight_column_fits_a_group_with_no_per_site_spread_unweighted(tmp_path: Path) -> None:
    """Regression (PR 912 follow-up on W5-05): in a group where no well has a per-site spread (every
    well is a count of 0 at every site, or a single site) the median weight is NaN. The emptied wells
    still dropped out of the fit while a note said they had been given the median weight."""
    frame = pd.DataFrame(
        {
            "fit_group": ["A", "A", "B", "B", "B"],
            "__well_row__": [0, 1, 2, 3, 4],
            "n_sites": [2, 2, 2, 2, 1],
            "response": [1.0, 2.0, 0.0, 0.0, 5.0],
            "response_sd": [1.0, 0.5, 0.0, 0.0, np.nan],
        }
    )
    notes: list[str] = []
    request = _request(tmp_path, readout="median", weighting="inverse_variance")
    assert dr._weight_column(frame, request, True, notes) == "weight"
    np.testing.assert_allclose(frame["weight"], [2.0, 8.0, 1.0, 1.0, 1.0])
    assert not any("have the same value at every site" in n for n in notes)
    assert any(n.startswith("1 fit group(s) have no well with a per-site spread") and "3 well(s)" in n for n in notes)
    assert not any("leaves them out of the fit" in n for n in notes)


@pytest.mark.parametrize("readout", ["sum", "count"])
def test_run_dose_response_inverse_variance_weights_a_total_by_its_own_variance(tmp_path: Path, readout: str) -> None:
    """Regression: a well's sum/count is the TOTAL of its m sites, with variance m * sd^2; it was
    weighted m / sd^2 like a mean, so a well with more sites counted m^2 times too much."""
    objects = _objects(compounds={"A": 0.3}).sample(frac=0.7, random_state=0)  # site counts vary
    extra = objects[objects["Metadata_Well"].isin(["A0r0", "V0"])].assign(scene_id=lambda f: f["scene_id"] + "x")
    root = _project(tmp_path, pd.concat([objects, extra], ignore_index=True))  # two wells with four sites
    request = _request(root, readout=readout, weighting="inverse_variance", write_outputs=False)
    result = run_dose_response(request)
    assert result.success, result.error_message
    wells = result.wells
    assert wells is not None and set(wells["n_sites"]) == {2, 4}
    sd = wells["response_sd"].to_numpy(dtype=float)
    with np.errstate(divide="ignore"):
        expected = np.where(sd > 0, 1.0 / (wells["n_sites"] * sd**2), np.nan)
    assert np.isfinite(expected).sum() > len(wells) // 2
    expected[sd == 0] = np.nanmedian(expected)  # sites that agree: the group's median weight (W5-05)
    np.testing.assert_allclose(wells["weight"], expected)


@pytest.mark.parametrize(
    ("kwargs", "objects_edit", "match"),
    [
        ({"dose_column": "Metadata_Dose"}, None, "dose_column='Metadata_Dose' not found"),
        ({"group_column": "Metadata_Gene"}, None, "group_column='Metadata_Gene' not found"),
        ({}, {"Metadata_Concentration": "DMSO"}, "No well has a dose above 0"),
        ({}, {"Metadata_Concentration": "lots"}, "Cannot read 'lots'"),
        ({"classes": ("nothing",)}, None, "No objects left"),
    ],
)
def test_run_dose_response_reports_configuration_errors(
    tmp_path: Path, kwargs: dict[str, object], objects_edit: dict[str, object] | None, match: str
) -> None:
    objects = _objects(compounds={"A": 0.3})
    if objects_edit:
        objects = objects.assign(**objects_edit)
    result = run_dose_response(_request(_project(tmp_path, objects), **kwargs))
    assert not result.success
    assert match in result.error_message


def test_run_dose_response_without_a_feature_table(tmp_path: Path) -> None:
    result = run_dose_response(_request(tmp_path))
    assert not result.success
    assert "No feature table" in result.error_message


def test_run_dose_response_finds_the_tables_the_viewer_reads(tmp_path: Path) -> None:
    """A batch-output CSV name and a parquet dataset directory both resolve like the Data Viewer's discovery."""
    objects = _objects(compounds={"A": 0.3})
    batch = tmp_path / "batch"
    (batch / "features").mkdir(parents=True)
    objects.to_csv(batch / "features" / "Raw_features_20260101_120000.csv", index=False)
    dataset = tmp_path / "dataset"
    (dataset / "features" / "features.parquet").mkdir(parents=True)
    half = len(objects) // 2
    objects.iloc[:half].to_parquet(dataset / "features" / "features.parquet" / "part-0.parquet", index=False)
    objects.iloc[half:].to_parquet(dataset / "features" / "features.parquet" / "part-1.parquet", index=False)
    for root in (batch, dataset):
        result = run_dose_response(_request(root, write_outputs=False))
        assert result.success, result.error_message
        assert result.n_wells == 9 * 3 + 6


def test_run_dose_response_site_level_without_well_column_and_one_group(tmp_path: Path) -> None:
    objects = _objects(compounds={"A": 0.3}).drop(columns=["Metadata_Well"])
    result = run_dose_response(_request(_project(tmp_path, objects), group_column="", write_outputs=False))
    assert result.success, result.error_message
    assert result.n_groups == 1
    assert {f.group for f in result.fits} == {None}
    assert result.n_wells == (9 * 3 + 6) * 2  # one point per site
    assert any("own well" in w for w in result.warnings)


# --------------------------------------------------------------------------
# Store path
# --------------------------------------------------------------------------


# The viewer's own FilterSpec, so the store path is tested against the fields it really has.
_Spec = FilterSpec


class _FakeStore:
    """Answers group_summary with the pandas reference aggregation, recording every call."""

    def __init__(self, objects: pd.DataFrame) -> None:
        self.objects = objects
        self.summary_calls: list[dict[str, object]] = []
        self.page_calls: list[dict[str, object]] = []

    def all_columns(self) -> list[str]:
        return list(self.objects.columns)

    def group_summary(self, value_col, keys, statistic, spec=None, positive=None, level="well"):  # noqa: ANN001, ANN201
        self.summary_calls.append(
            {"value_col": value_col, "keys": list(keys), "statistic": statistic, "spec": spec, "positive": positive}
        )
        carried = [k for k in keys if k not in ("Metadata_Plate", "Metadata_Well")]
        return aggregate_wells(self.objects, Readout(statistic, value_col, positive), keys=carried, level=level)

    def get_table_page(self, columns, spec=None, limit=200, offset=0, order_by=None, desc=False):  # noqa: ANN001, ANN201
        self.page_calls.append({"columns": list(columns), "spec": spec, "limit": limit})
        return self.objects[list(columns)]


def test_run_dose_response_from_store_pools_every_scene(tmp_path: Path) -> None:
    store = _FakeStore(_objects())
    request = _request(tmp_path, write_outputs=False)
    result = run_dose_response(request, store, spec=_Spec(scene="A0r0_s0"))
    assert result.success, result.error_message
    (call,) = store.summary_calls
    assert call["spec"] == _Spec(scene=None)
    assert call["keys"][:4] == ["Metadata_Plate", "Metadata_Well", "Metadata_Concentration", "Metadata_Compound"]
    assert call["statistic"] == "median" and call["value_col"] == "gpu_volume_um3"
    for compound, ec50 in TRUE_EC50.items():
        best = next(f for f in result.fits if f.group == compound and f.best)
        assert best.derived["ec50"] == pytest.approx(ec50, rel=0.15)


def test_run_dose_response_from_store_drops_a_several_scene_pick(tmp_path: Path) -> None:
    """Regression: the scene selectors are dropped together; a ``scenes`` pick used to narrow the wells."""
    store = _FakeStore(_objects(compounds={"A": 0.3}))
    spec = FilterSpec(scenes=("A0r0_s0", "A0r0_s1"), classes=("big",))
    result = run_dose_response(_request(tmp_path, write_outputs=False), store, spec=spec)
    assert result.success, result.error_message
    (call,) = store.summary_calls
    assert call["spec"] == FilterSpec(classes=("big",))


def test_run_dose_response_from_store_applies_classes_and_vehicle_threshold(tmp_path: Path) -> None:
    store = _FakeStore(_objects(compounds={"A": 0.3}))
    request = _request(
        tmp_path,
        readout="fraction_positive",
        positive_kind="vehicle_percentile",
        positive_value=90,
        classes=("big", "small"),
        write_outputs=False,
    )
    result = run_dose_response(request, store, spec=_Spec())
    assert result.success, result.error_message
    (page,) = store.page_calls
    assert page["spec"] == _Spec(classes=("big", "small"))
    assert page["columns"][0] == "gpu_volume_um3"
    positive = store.summary_calls[0]["positive"]
    assert isinstance(positive, PositiveRule) and positive.kind == "threshold"
    vehicle = store.objects["Metadata_Compound"] == "DMSO"
    assert positive.value == pytest.approx(np.percentile(store.objects.loc[vehicle, "gpu_volume_um3"], 90))


def test_run_dose_response_from_store_without_spec_uses_an_empty_filter(tmp_path: Path) -> None:
    store = _FakeStore(_objects(compounds={"A": 0.3}))
    result = run_dose_response(_request(tmp_path, classes=("big",), write_outputs=False), store)
    assert result.success, result.error_message
    assert store.summary_calls[0]["spec"] == FilterSpec(classes=("big",))


def test_run_dose_response_from_store_reports_missing_columns(tmp_path: Path) -> None:
    store = _FakeStore(_objects(compounds={"A": 0.3}).drop(columns=["Metadata_Compound"]))
    result = run_dose_response(_request(tmp_path), store, spec=_Spec())
    assert not result.success
    assert "group_column='Metadata_Compound' not found in the Data Viewer store" in result.error_message
    assert not store.summary_calls


class _ClassStore(_FakeStore):
    """The fake store plus the viewer's class filter: objects outside ``spec.classes`` are left out."""

    def group_summary(self, value_col, keys, statistic, spec=None, positive=None, level="well"):  # noqa: ANN001, ANN201
        objects = self.objects
        if spec is not None and spec.classes:
            objects = objects[objects[spec.classes_column].isin(spec.classes)]
        carried = [k for k in keys if k not in ("Metadata_Plate", "Metadata_Well")]
        return aggregate_wells(objects, Readout(statistic, value_col, positive), keys=carried, level=level)


def test_counts_with_empty_sites_matches_the_counted_reference() -> None:
    frame = _two_site_well()
    store = _ClassStore(frame)
    keys = ["Metadata_Plate", "Metadata_Well"]
    wells = dr._counts_with_empty_sites(store, keys, FilterSpec(classes=("m",)), FilterSpec(), by_well=True)
    counted = (frame["predicted_class"] == "m").to_numpy(dtype=bool)
    ref = aggregate_wells(frame, Readout("count"), counted=counted)
    cols = [*keys, "value", "sd", "n_objects", "n_sites"]
    pd.testing.assert_frame_equal(wells[cols], ref[cols], check_dtype=False)
    sites = dr._counts_with_empty_sites(store, keys, FilterSpec(classes=("i",)), FilterSpec(), by_well=False)
    assert sites.set_index("scene_id")["value"].to_dict() == {"s1": 1.0, "s2": 1.0, "s3": 0.0}
    assert sites["n_sites"].eq(1).all()


def _classified_project(root: Path, objects: pd.DataFrame) -> Path:
    """:func:`_project` plus a classifier run: the viewer's store reads classes from its predictions."""
    objects = objects.assign(timepoint=0)
    _project(root, objects)
    run = root / "classifier_predictions" / "rf_1"
    run.mkdir(parents=True)
    objects[["scene_id", "timepoint", "object_id", "predicted_class"]].to_csv(run / "predictions.csv", index=False)
    return root


@pytest.mark.parametrize("level", ["well", "site"])
def test_run_dose_response_from_a_store_counts_a_class_at_zero_where_it_is_absent(tmp_path: Path, level: str) -> None:
    """Regression (FU-11, the store path of W2-34): the class filter went into the store's spec, so a
    count of the class lost every well (site) the top dose emptied of it instead of fitting 0. The
    store path now gives the feature-table path's wells, value for value."""
    objects = _objects(compounds={"A": 0.3})
    top = objects["Metadata_Concentration"] == f"{DOSES_UM[-1] * 1000:g} nM"
    objects.loc[top, "predicted_class"] = "small"
    root = _classified_project(tmp_path, objects)
    request = _request(root, readout="count", classes=("big",), aggregation_level=level, write_outputs=False)
    store = TrackDataStore(discover_sources(root), use_cache=False)
    try:
        from_store = run_dose_response(request, store, spec=FilterSpec(scene="S0"))
    finally:
        store.close()
    from_table = run_dose_response(request)
    assert from_store.success and from_table.success, (from_store.error_message, from_table.error_message)
    per_well = level == "well"
    assert from_store.n_wells == from_table.n_wells == (9 * 3 + 6) * (1 if per_well else 2)
    store_wells, table_wells = from_store.wells, from_table.wells
    assert store_wells is not None and table_wells is not None
    emptied = store_wells[store_wells["dose"] == store_wells["dose"].max()]
    assert len(emptied) == 3 * (1 if per_well else 2) and (emptied["value"] == 0).all()
    key = ["fit_group", "Metadata_Well"] + ([] if per_well else ["scene_id"])
    cols = [*key, "dose", "value", "sd", "n_objects", "n_sites"]
    pd.testing.assert_frame_equal(
        store_wells[cols].sort_values(key).reset_index(drop=True),
        table_wells[cols].sort_values(key).reset_index(drop=True),
        check_dtype=False,
    )


def test_run_dose_response_from_a_store_refuses_a_count_of_an_absent_class(tmp_path: Path) -> None:
    root = _classified_project(tmp_path, _objects(compounds={"A": 0.3}))
    request = _request(root, readout="count", classes=("no_such_class",), write_outputs=False)
    store = TrackDataStore(discover_sources(root), use_cache=False)
    try:
        result = run_dose_response(request, store, spec=FilterSpec())
    finally:
        store.close()
    assert not result.success
    assert "No objects left to aggregate" in result.error_message


def test_run_dose_response_in_a_comparison_keeps_each_projects_wells_apart(tmp_path: Path) -> None:
    """Regression (FU-21): a comparison store's wells were keyed by plate and well alone, so two
    projects without a plate column (or sharing a plate barcode) fitted each well name once, its value
    pooled over both projects' objects."""
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import ProjectEntry

    objects = _objects(compounds={"A": 0.3}).drop(columns=["Metadata_Plate"])
    a = _project(tmp_path / "a", objects)
    b = _project(tmp_path / "b", objects.assign(gpu_volume_um3=objects["gpu_volume_um3"] + 1000.0))
    store = MultiProjectDataStore([ProjectEntry(root=a, dataset_id="a"), ProjectEntry(root=b, dataset_id="b")])
    try:
        result = run_dose_response(_request(tmp_path, write_outputs=False), store, spec=FilterSpec())
    finally:
        store.close()
    assert result.success, result.error_message
    wells = result.wells
    assert wells is not None and result.n_wells == 2 * (9 * 3 + 6)
    vehicle = wells[wells["role"] == "vehicle"].groupby("dataset_id")["value"].median()
    assert vehicle["b"] - vehicle["a"] == pytest.approx(1000.0, abs=10.0)
    assert (wells["n_sites"] == 2).all()


def test_run_dose_response_from_store_accepts_count_and_fraction_columns(tmp_path: Path) -> None:
    class _Minimal(_FakeStore):
        def group_summary(self, value_col, keys, statistic, spec=None, positive=None, level="well"):  # noqa: ANN001, ANN201
            wells = super().group_summary(value_col, keys, statistic, spec, positive, level)
            return wells.drop(columns=["value", "sd", "n_sites"])

    store = _Minimal(_objects(compounds={"A": 0.3}))
    result = run_dose_response(_request(tmp_path, readout="count", write_outputs=False), store, spec=_Spec())
    assert result.success, result.error_message
    wells = result.wells
    assert wells is not None
    assert (wells["value"] == wells["n_objects"]).all()
    assert wells["n_sites"].eq(1).all()


# --------------------------------------------------------------------------
# Data Viewer chart
# --------------------------------------------------------------------------


class _ViewStore(_FakeStore):
    """The fake store plus the distinct values the viewer's dose chart probes, recording each probe."""

    def __init__(self, objects: pd.DataFrame) -> None:
        super().__init__(objects)
        self.probed: list[str] = []

    def category_values(self, column: str) -> list[str]:
        self.probed.append(column)
        return [str(v) for v in self.objects[column].dropna().unique()]


def test_prepare_wells_parses_doses_roles_and_the_response(tmp_path: Path) -> None:
    store = _FakeStore(_objects(compounds={"A": 0.3}))
    prepared = dr.prepare_wells(_request(tmp_path, write_outputs=False), store, spec=FilterSpec())
    wells = prepared.wells
    assert prepared.by_well and prepared.unit == "uM"
    assert set(wells["role"]) == {"treated", "vehicle"}
    assert sorted(wells.loc[wells["role"] == "treated", "dose"].unique()) == pytest.approx(DOSES_UM)
    assert (wells.loc[wells["role"] == "vehicle", "dose"] == 0).all()
    assert (wells["response"] == wells["value"]).all()  # normalization 'none'


def test_prepare_wells_refuses_an_empty_well_table(tmp_path: Path) -> None:
    class _Empty(_FakeStore):
        def group_summary(self, value_col, keys, statistic, spec=None, positive=None, level="well"):  # noqa: ANN001, ANN201
            return super().group_summary(value_col, keys, statistic, spec, positive, level).iloc[0:0]

    with pytest.raises(ValueError, match="No wells to fit"):
        dr.prepare_wells(_request(tmp_path), _Empty(_objects(compounds={"A": 0.3})))


def test_find_dose_column_probes_dose_named_columns_first() -> None:
    values = {
        "Metadata_Plate": ["P1"],
        "Metadata_Treatment": ["10 uM", "1 uM"],
        "Metadata_Concentration": ["10", "1", "0"],
        "Metadata_ConcentrationUnit": ["uM"],
        "gpu_volume_um3": ["1.0"],
    }
    probed: list[str] = []

    def _values(column: str) -> list[str]:
        probed.append(column)
        return values[column]

    assert dr.find_dose_column(values, _values) == "Metadata_Concentration"
    assert probed == ["Metadata_Concentration"]
    del values["Metadata_Concentration"]
    probed.clear()
    assert dr.find_dose_column(values, _values) == "Metadata_Treatment"  # a unit in the values qualifies it
    assert "gpu_volume_um3" not in probed
    assert dr.find_dose_column(["Metadata_Plate"], _values) is None


def test_dose_group_column_prefers_a_metadata_colour_and_falls_back_to_the_compound() -> None:
    cols = ["Metadata_Compound", "Metadata_CellLine", "Metadata_Concentration", "Metadata_Well", "predicted_class"]
    assert dr.dose_group_column(cols, "Metadata_CellLine", "Metadata_Concentration") == "Metadata_CellLine"
    for colour in ("predicted_class", "Metadata_Well", "Metadata_Concentration", None, "missing"):
        assert dr.dose_group_column(cols, colour, "Metadata_Concentration") == "Metadata_Compound"
    assert dr.dose_group_column(["Metadata_Concentration"], None, "Metadata_Concentration") is None


def test_dose_chart_data_plots_per_well_medians_over_the_whole_plate(tmp_path: Path) -> None:
    store = _ViewStore(_objects(compounds={"A": 0.3}))
    data = dr.dose_chart_data(store, FilterSpec(scene="A0r0_s0"), "gpu_volume_um3", color_by="predicted_class")
    assert (data.dose_column, data.group_column, data.unit, data.by_well) == (
        "Metadata_Concentration",
        "Metadata_Compound",
        "uM",
        True,
    )
    (call,) = store.summary_calls
    assert call["spec"] == FilterSpec() and call["statistic"] == dr.VIEW_READOUT
    assert len(data.wells) == 9 * 3 + 6  # one row per well, every scene pooled
    assert data.axis.vehicle_x is not None and data.axis.vehicle_x < min(DOSES_UM)
    assert "vehicle" in data.axis.ticktext


def test_dose_chart_data_uses_sites_without_well_values(tmp_path: Path) -> None:
    objects = _objects(compounds={"A": 0.3}).assign(Metadata_Well=None)
    data = dr.dose_chart_data(_ViewStore(objects), None, "gpu_volume_um3")
    assert not data.by_well
    assert len(data.wells) == (9 * 3 + 6) * 2  # one point per site (scene)


def test_dose_chart_data_says_what_is_missing(tmp_path: Path) -> None:
    no_dose = _objects(compounds={"A": 0.3}).drop(columns=["Metadata_Concentration"])
    with pytest.raises(ValueError, match="No dose column.*Edit plate map"):
        dr.dose_chart_data(_ViewStore(no_dose), None, "gpu_volume_um3")
    with pytest.raises(ValueError, match="Pick a numeric Y feature"):
        dr.dose_chart_data(_ViewStore(_objects(compounds={"A": 0.3})), None, None)
