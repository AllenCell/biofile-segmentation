"""Unit tests for DoseResponseRequest validation and DoseResponseResult serialisation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.curve_fits import CurveFit
from bfs2.types.requests import (
    DOSE_NORMALIZATIONS,
    DOSE_READOUTS,
    DoseResponseRequest,
)
from bfs2.types.results import DoseResponseResult

pytestmark = pytest.mark.unit


def _request(tmp_path: Path, **kwargs: object) -> DoseResponseRequest:
    kwargs.setdefault("feature", "gpu_volume_um3")
    return DoseResponseRequest(output_dir=tmp_path, **kwargs)  # type: ignore[arg-type]


def test_dose_response_request_defaults(tmp_path: Path) -> None:
    request = _request(tmp_path)
    assert request.readout == "median"
    assert request.normalization == "none"
    assert request.dose_column == "Metadata_Concentration"
    assert request.group_column == "Metadata_Compound"
    assert request.models == ("constant", "hill4", "hill3")
    assert request.control_column == "Metadata_control_type" and request.negcon_label == "negcon"
    assert request.include_zero_dose is True
    assert "fraction_positive" in DOSE_READOUTS and "percent_inhibition" in DOSE_NORMALIZATIONS


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("readout", "mode"),
        ("normalization", "percent_of_control"),
        ("aggregation_level", "plate"),
        ("positive_kind", "quantile"),
        ("weighting", "poisson"),
        ("ci_method", "profile"),
        ("criterion", "aic"),
    ],
)
def test_dose_response_request_rejects_unknown_literal_values(tmp_path: Path, field: str, value: str) -> None:
    with pytest.raises(ValueError, match=f"{field}={value!r} is not a recognised value. Expected one of"):
        _request(tmp_path, **{field: value})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"models": ("hill4", "hil3")}, r"Unknown curve model\(s\) \['hil3'\]"),
        ({"models": ""}, "models is empty"),
        ({"dose_column": ""}, "dose_column is empty"),
        ({"normalization": "percent_inhibition", "poscon_label": ""}, "needs poscon_label"),
        ({"readout": "fraction_positive"}, "label that counts as positive"),
        ({"readout": "fraction_positive", "positive_kind": "vehicle_percentile", "positive_value": 150}, "percentile"),
        ({"feature": ""}, "summarises an object feature"),
        ({"fixed": {"plateau_height": 1.0}}, "Cannot fix unknown parameter"),
        ({"confidence": 1.5}, "confidence=1.5"),
        ({"dose_unit": "furlongs"}, "dose_unit: Unknown concentration unit"),
    ],
)
def test_dose_response_request_validates_against_the_analytics_vocabularies(
    tmp_path: Path, kwargs: dict[str, object], match: str
) -> None:
    # Structural checks raise when the request is built; the analytics vocabularies (models, units,
    # readout rule, fit options) are checked by validate_request, which run_dose_response calls first,
    # because bfs2.types may not import bfs2.analytics (tach.toml).
    from bfs2.analytics.dose_response import run_dose_response, validate_request

    with pytest.raises(ValueError, match=match):
        request = _request(tmp_path, **kwargs)
        validate_request(request)
    try:
        request = _request(tmp_path, **kwargs)
    except ValueError:
        return  # a structural problem: the request cannot even be built
    result = run_dose_response(request)
    assert not result.success
    assert result.error_message is not None
    assert result.error_message  # the same validation message reaches the run result


def test_dose_response_request_coerces_csv_strings(tmp_path: Path) -> None:
    request = _request(
        tmp_path,
        models="hill4, hill3",
        classes="mitotic,interphase",
        batch_columns="Metadata_Plate",
        group_column="",
        feature_table=str(tmp_path / "features.parquet"),
        plate_map="",
    )
    assert request.models == ("hill4", "hill3")
    assert request.classes == ("mitotic", "interphase")
    assert request.batch_columns == ("Metadata_Plate",)
    assert request.group_column is None
    assert request.feature_table == tmp_path / "features.parquet"
    assert request.plate_map is None


def test_dose_response_request_keeps_the_base_output_dir_rule() -> None:
    with pytest.raises(ValueError, match="relative and no project_root"):
        DoseResponseRequest(output_dir=Path("relative"), feature="x")


def test_dose_response_result_to_dict_is_strict_json(tmp_path: Path) -> None:
    fit = CurveFit(model="hill4", group="A", ok=True, params={"bottom": 1.0, "top": math.nan}, flags=["no_dose_effect"])
    result = DoseResponseResult(
        analysis_id="a",
        run_id="r",
        output_dir=tmp_path,
        wells_path=tmp_path / "wells.csv",
        fits_path=tmp_path / "fits.csv",
        fits=[fit],
        wells=pd.DataFrame({"dose": [0.0, 1.0]}),
        n_wells=2,
        n_groups=1,
        dose_unit="uM",
        flags=["no_dose_effect"],
        warnings=["1 well(s) have no dose"],
    )
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["fits"][0]["params"] == {"bottom": 1.0, "top": None}
    assert payload["wells_path"] == str(tmp_path / "wells.csv")
    assert payload["n_wells"] == 2 and payload["dose_unit"] == "uM"
    assert payload["flags"] == ["no_dose_effect"] and payload["warnings"] == ["1 well(s) have no dose"]
    assert "wells" not in payload  # the rows live in wells.csv, not in the summary
    assert CurveFit.from_dict(payload["fits"][0]).group == "A"


def test_dose_response_result_failure_to_dict() -> None:
    payload = DoseResponseResult(success=False, error_message="boom").to_dict()
    assert payload["success"] is False and payload["error_message"] == "boom"
    assert payload["fits"] == [] and payload["wells_path"] is None
