"""Unit tests for classification-based training-slice filtering."""

from __future__ import annotations

from collections import Counter

import pandas as pd
import pytest

from bfs2.training.class_filter import (
    ClassRule,
    count_classes,
    discover_predictions_csv,
    extract_timepoint,
    load_label_class_map,
    matches_any,
    parse_class_rule,
    parse_class_rules,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    "spec,name,op,threshold",
    [
        ("apoptosis>3", "apoptosis", ">", 3),
        ("metaphase>=2", "metaphase", ">=", 2),
        ("Interphase < 5", "interphase", "<", 5),
        ("artifact<=0", "artifact", "<=", 0),
        ("mitotic==1", "mitotic", "==", 1),
    ],
)
def test_parse_class_rule_parses_operators(spec, name, op, threshold):
    """Test that rule strings parse into class/op/threshold."""
    rule = parse_class_rule(spec)
    assert rule == ClassRule(class_name=name, op=op, threshold=threshold)


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["apoptosis", "apoptosis>", ">3", "apoptosis>two", ""])
def test_parse_class_rule_rejects_malformed(bad):
    """Test that malformed rule strings raise ValueError."""
    with pytest.raises(ValueError):
        parse_class_rule(bad)


@pytest.mark.unit
def test_parse_class_rules_skips_blanks():
    """Test that blank entries are ignored."""
    rules = parse_class_rules(["apoptosis>3", "", "  "])
    assert len(rules) == 1


@pytest.mark.unit
def test_class_rule_is_satisfied():
    """Test rule evaluation against class counts."""
    counts = Counter({"apoptosis": 4, "metaphase": 1})
    assert parse_class_rule("apoptosis>3").is_satisfied(counts)
    assert not parse_class_rule("apoptosis>4").is_satisfied(counts)
    assert parse_class_rule("metaphase>=1").is_satisfied(counts)
    assert parse_class_rule("interphase==0").is_satisfied(counts)  # missing class -> 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "filename,expected",
    [
        ("data_S0_C0_T0055.tif", 55),
        ("v0.tif", None),
        ("scene_T3_masks.tif", 3),
        ("T0001.tif", 1),
    ],
)
def test_extract_timepoint(filename, expected):
    """Test timepoint extraction from filenames."""
    assert extract_timepoint(filename) == expected


@pytest.mark.unit
def test_count_classes_maps_labels():
    """Test that labels are mapped to classes and counted."""
    label_class_map = {1: "apoptosis", 2: "apoptosis", 3: "metaphase"}
    counts = count_classes([1, 2, 3, 99], label_class_map)  # 99 unmapped -> ignored
    assert counts == Counter({"apoptosis": 2, "metaphase": 1})


@pytest.mark.unit
def test_matches_any():
    """Test that matches_any is True only when a rule fires."""
    counts = Counter({"apoptosis": 4})
    assert matches_any(counts, [parse_class_rule("apoptosis>3")])
    assert not matches_any(counts, [parse_class_rule("metaphase>0")])
    assert not matches_any(counts, [])


@pytest.mark.unit
def test_discover_predictions_csv_walks_up(tmp_path):
    """Test that predictions.csv is found by walking up the project tree."""
    project = tmp_path / "proj"
    masks = project / "segmented" / "nuclei"
    masks.mkdir(parents=True)
    cls_dir = project / "classification"
    cls_dir.mkdir()
    preds = cls_dir / "predictions.csv"
    preds.write_text("object_id,timepoint,predicted_class\n1,0,apoptosis\n")

    found = discover_predictions_csv(masks / "T0000_masks.tif")
    assert found == preds


@pytest.mark.unit
def test_discover_predictions_csv_missing_returns_none(tmp_path):
    """Test that a missing predictions.csv yields None."""
    d = tmp_path / "loose"
    d.mkdir()
    assert discover_predictions_csv(d / "x_masks.tif") is None


@pytest.mark.unit
def test_load_label_class_map_filters_timepoint(tmp_path):
    """Test that the label->class map is filtered to the requested timepoint."""
    csv = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "object_id": [1, 2, 1, 2],
            "timepoint": [0, 0, 1, 1],
            "predicted_class": ["apoptosis", "metaphase", "interphase", "interphase"],
        }
    ).to_csv(csv, index=False)

    m0 = load_label_class_map(csv, timepoint=0)
    assert m0 == {1: "apoptosis", 2: "metaphase"}
    m1 = load_label_class_map(csv, timepoint=1)
    assert m1 == {1: "interphase", 2: "interphase"}


@pytest.mark.unit
def test_load_label_class_map_confidence_filter(tmp_path):
    """Test that low-confidence predictions are dropped."""
    csv = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "object_id": [1, 2],
            "timepoint": [0, 0],
            "predicted_class": ["apoptosis", "metaphase"],
            "confidence": [0.95, 0.40],
        }
    ).to_csv(csv, index=False)

    m = load_label_class_map(csv, timepoint=0, min_confidence=0.5)
    assert m == {1: "apoptosis"}


@pytest.mark.unit
def test_load_label_class_map_single_timepoint_mismatch_returns_empty(tmp_path):
    """Test that a single-timepoint CSV is NOT applied to a mismatched volume.

    Regression for the nunique()>1 guard: predictions only for T5 must not be
    applied when the trainer asks for timepoint=3.
    """
    csv = tmp_path / "predictions.csv"
    pd.DataFrame(
        {"object_id": [1, 2, 3], "timepoint": [5, 5, 5], "predicted_class": ["apoptosis", "apoptosis", "apoptosis"]}
    ).to_csv(csv, index=False)

    assert load_label_class_map(csv, timepoint=3) == {}  # no T3 rows -> empty
    assert load_label_class_map(csv, timepoint=5) == {1: "apoptosis", 2: "apoptosis", 3: "apoptosis"}
