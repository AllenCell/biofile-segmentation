"""Unit tests for bfs2.analytics.batch_qc.design, end to end through attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from batch_qc_synth import FEATURES, make_batches

pytest.importorskip("sklearn")

from bfs2.analytics.batch_qc import design, metrics, mixing, severity  # noqa: E402
from bfs2.analytics.batch_qc.types import BridgeUnit, SeverityRubric  # noqa: E402

pytestmark = pytest.mark.unit


def _assess(frame: pd.DataFrame, biology=("predicted_class",)) -> dict:
    """metrics -> design -> severity on a synthetic table; groups by name."""
    stats, _ = metrics.univariate_stats(frame, list(FEATURES), "batch")
    groups = metrics.feature_groups(FEATURES)
    info = design.detect_design(frame, "batch", biology_columns=biology)
    bridges = design.bridge_residuals(frame, groups, "batch", info.bridges)
    mix = [m for name, cols in groups.items() for m in mixing.mixing_metrics(frame, cols, "batch", group=name)]
    summary = metrics.summarize_groups(stats, bridge_stats=bridges, mixing=mix)
    return {g.group: g for g in severity.assess_groups(summary, info, SeverityRubric())}


# ---------------------------------------------------------------------------- bridges


def test_find_bridge_units_on_a_plate_where_one_well_spans_two_batches():
    frame = make_batches(n_batches=3, units_per_batch=3, cells_per_unit=50, bridge=True)
    bridges = design.find_bridge_units(frame, "batch")
    assert bridges == (
        BridgeUnit(column="Metadata_Well", value="B03", batches=("B0", "B1"), n_cells=(50, 50)),
        BridgeUnit(column="Metadata_Well", value="C03", batches=("B1", "B2"), n_cells=(50, 50)),
    )
    assert design.find_bridge_units(make_batches(n_batches=3, units_per_batch=3, cells_per_unit=50), "batch") == ()


def test_find_bridge_units_needs_enough_cells_on_each_side():
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=50, bridge=True)
    thin = frame.drop(frame[(frame["batch"] == "B1") & (frame["Metadata_Well"] == "B02")].index[10:])
    assert design.find_bridge_units(thin, "batch", min_cells=30) == ()
    assert len(design.find_bridge_units(thin, "batch", min_cells=10)) == 1


def test_find_bridge_units_accepts_a_control_label_and_stage_positions():
    frame = make_batches(n_batches=3, units_per_batch=2, cells_per_unit=60)
    frame["Metadata_Treatment"] = np.where(frame["scene_key"] == "S0", "DMSO", "drug")
    frame["Metadata_StageXY"] = frame["Metadata_Well"]
    frame.loc[(frame["batch"] == "B2") & (frame["scene_key"] == "S1"), "Metadata_StageXY"] = "B02"
    bridges = design.find_bridge_units(
        frame, "batch", ("Metadata_StageXY", "Missing_Column"), control=("Metadata_Treatment", "DMSO")
    )
    assert [(b.column, b.value, b.batches) for b in bridges] == [
        ("Metadata_StageXY", "B02", ("B0", "B2")),
        ("control:Metadata_Treatment", "DMSO", ("B0", "B1", "B2")),
    ]
    # The control unit can be used for bridge residuals like any other.
    stats = design.bridge_residuals(frame, {"morphology": ["cp_Solidity_C0_nuclei"]}, "batch", bridges[1:])
    assert [(s.batch_a, s.batch_b) for s in stats] == [("B0", "B1"), ("B0", "B2"), ("B1", "B2")]
    assert all(s.n_a == 60 and s.n_features == 1 for s in stats)


def test_find_bridge_units_does_not_bridge_one_well_label_on_two_plates():
    # Plates P1 and P2 both have wells B01 and B02: the same labels, different physical wells.
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=50, seed=5)
    frame["Metadata_Well"] = frame["Metadata_Well"].str.replace("C", "B")
    frame["Metadata_Plate"] = np.where(frame["batch"] == "B0", "P1", "P2")
    assert design.find_bridge_units(frame, "batch") == ()
    assert design.find_bridge_units(frame, "Metadata_Plate") == ()
    info = design.detect_design(frame, "Metadata_Plate")
    assert "No unit (Metadata_Well) was imaged in two batches" in " | ".join(info.warnings)
    # Without a plate on any row these are still two plates' B01: no row names one physical well.
    frame["Metadata_Plate"] = None
    assert design.find_bridge_units(frame, "batch") == ()
    # Without a plate column the well label is all there is, as before.
    bridges = design.find_bridge_units(frame.drop(columns="Metadata_Plate"), "batch")
    assert [(b.value, b.plate) for b in bridges] == [("B01", None), ("B02", None)]


def test_find_bridge_units_leaves_out_rows_whose_plate_is_missing():
    """Regression: a missing plate was keyed as one more plate, so two unlabelled plates' A01, each imaged in its
    own batch, became one bridge unit (as the assistant's design summary no longer counts them, since W7-09)."""
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=50, seed=5)
    frame["Metadata_Well"] = np.where(frame["scene_key"] == "S0", "A01", "A02")
    # A02 is plate P1, re-imaged in both batches; each batch's A01 is an unlabelled plate of its own.
    frame["Metadata_Plate"] = np.where(frame["Metadata_Well"] == "A02", "P1", None)
    bridges = design.find_bridge_units(frame, "batch")
    assert [(b.value, b.plate, b.batches) for b in bridges] == [("A02", "P1", ("B0", "B1"))]
    stats = design.bridge_residuals(frame, {"morphology": ["cp_Solidity_C0_nuclei"]}, "batch", bridges)
    assert [(s.unit, s.n_a, s.n_b) for s in stats] == [("P1 A02", 50, 50)]


def test_find_bridge_units_reads_the_plate_column_in_any_case():
    """Test that 'metadata_plate' qualifies a well as 'Metadata_Plate' does, as in the explore engine.

    Regression: Batch QC matched the exact name only, so a table with 'metadata_plate' bridged two
    plates' B01 as one physical well, while the explore engine kept them apart.
    """
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=50, seed=5)
    frame["Metadata_Well"] = frame["Metadata_Well"].str.replace("C", "B")
    frame["metadata_plate"] = np.where(frame["batch"] == "B0", "P1", "P2")
    assert design.find_bridge_units(frame, "batch") == ()
    assert design.find_bridge_units(frame, "metadata_plate") == ()
    frame["metadata_plate"] = "P1"  # one plate re-imaged: the well is the same well
    assert [(b.value, b.plate) for b in design.find_bridge_units(frame, "batch")] == [("B01", "P1"), ("B02", "P1")]


def test_bridge_residuals_of_a_re_imaged_plate_use_only_that_plates_well():
    # Two plates, both imaged in both batches, every well labelled A01: one bridge per plate.
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=50, seed=6)
    frame["Metadata_Well"] = "A01"
    frame["Metadata_Plate"] = frame["scene_key"].map({"S0": "P1", "S1": "P2"})
    bridges = design.find_bridge_units(frame, "batch")
    assert [(b.value, b.n_cells) for b in bridges] == [("A01", (50, 50)), ("A01", (50, 50))]
    assert [b.plate for b in bridges] == ["P1", "P2"]
    stats = design.bridge_residuals(frame, {"morphology": ["cp_Solidity_C0_nuclei"]}, "batch", bridges)
    assert [(s.n_a, s.n_b) for s in stats] == [(50, 50), (50, 50)]
    assert BridgeUnit.from_dict(bridges[0].to_dict()) == bridges[0]
    # Every place that names a unit tells the two plates' A01 apart.
    assert [b.label for b in bridges] == ["P1 A01", "P2 A01"]
    assert [s.unit for s in stats] == ["P1 A01", "P2 A01"]
    assert BridgeUnit("Metadata_Well", "A01", ("B0", "B1"), (50, 50)).label == "A01"


def test_bridge_residuals_are_clean_for_biology_and_shifted_for_a_technical_effect():
    frame = make_batches(n_batches=2, units_per_batch=3, cells_per_unit=200, bridge=True, shift=1.0, seed=2)
    groups = metrics.feature_groups(FEATURES)
    stats = {
        s.group: s for s in design.bridge_residuals(frame, groups, "batch", design.find_bridge_units(frame, "batch"))
    }
    assert stats["intensity:C0"].eps2_median > 0.14
    assert stats["morphology"].eps2_median < 0.01
    assert stats["intensity:C0"].unit == "B03" and stats["intensity:C0"].n_features == 3


def test_bridge_residuals_cap_cells_skip_short_and_missing_features_deterministically():
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=200, bridge=True, shift=0.5, seed=3)
    frame.loc[frame["batch"] == "B1", "cp_Solidity_C0_nuclei"] = np.nan
    bridges = design.find_bridge_units(frame, "batch")
    groups = {"morphology": ["cp_Solidity_C0_nuclei", "absent_column"], "intensity:C0": ["gpu_int_mean_C0_nuclei"]}
    first = design.bridge_residuals(frame, groups, "batch", bridges, max_cells_per_side=50, seed=1)
    again = design.bridge_residuals(frame, groups, "batch", bridges, max_cells_per_side=50, seed=1)
    assert first == again
    by_group = {s.group: s for s in first}
    assert by_group["morphology"].n_features == 0 and by_group["morphology"].eps2_median is None
    assert by_group["intensity:C0"].n_a == 50 and by_group["intensity:C0"].n_b == 50


# ---------------------------------------------------------------------------- confounding and controls


def test_confounding_is_one_for_a_batch_identical_class_and_low_for_random_classes():
    confounded = make_batches(n_batches=3, units_per_batch=2, cells_per_unit=50, confounded_classes=True)
    (stat,) = design.confounding(confounded, "batch", ["predicted_class", "not_a_column", "batch"])
    assert stat.cramers_v == pytest.approx(1.0)
    assert stat.confined_levels == ("class0", "class1", "class2")
    assert stat.n_levels == 3
    balanced = make_batches(n_batches=3, units_per_batch=2, cells_per_unit=200, seed=4)
    (stat,) = design.confounding(balanced, "batch", ["predicted_class"])
    assert stat.cramers_v < 0.1 and stat.confined_levels == ()


def test_confounding_ignores_missing_values_and_reports_one_level_as_undefined():
    frame = pd.DataFrame({"batch": ["a", "a", "b", "b", None], "cls": ["x", None, "x", "x", "y"]})
    (stat,) = design.confounding(frame, "batch", ["cls"], min_level_cells=1)
    assert stat.cramers_v is None and stat.n_levels == 1


def test_controls_in_every_batch_names_the_batches_without_controls():
    frame = make_batches(n_batches=3, units_per_batch=2, cells_per_unit=40)
    frame["Metadata_Treatment"] = np.where((frame["scene_key"] == "S0") & (frame["batch"] != "B2"), "DMSO", "drug")
    assert design.controls_in_every_batch(frame, "batch", "Metadata_Treatment", "DMSO") == (False, ("B2",))
    frame["Metadata_Treatment"] = np.where(frame["scene_key"] == "S0", "DMSO", "drug")
    assert design.controls_in_every_batch(frame, "batch", "Metadata_Treatment", "DMSO") == (True, ())
    with pytest.raises(KeyError, match="Metadata_Treatment"):
        design.controls_in_every_batch(frame.drop(columns="Metadata_Treatment"), "batch", "Metadata_Treatment", "DMSO")


def test_detect_design_warns_about_missing_bridges_confounding_and_controls():
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=50, confounded_classes=True)
    frame["Metadata_Treatment"] = np.where(frame["batch"] == "B0", "DMSO", "drug")
    info = design.detect_design(
        frame, "batch", biology_columns=("predicted_class", "Metadata_Dose"), control=("Metadata_Treatment", "DMSO")
    )
    text = " | ".join(info.warnings)
    assert "No unit (Metadata_Well) was imaged in two batches" in text
    assert "confounded with predicted_class" in text
    assert "2 of 2 levels of predicted_class appear in only one batch" in text
    assert "['Metadata_Dose']" in text
    assert "Batches without >= 30 'DMSO' control rows: ['B1']" in text
    assert info.max_cramers_v == pytest.approx(1.0)
    assert info.controls_in_every_batch is False
    assert info.batches == ("B0", "B1")


def test_detect_design_partial_confounding_and_absent_control_column():
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=100, bridge=True, seed=5)
    rng = np.random.default_rng(0)
    frame["predicted_class"] = np.where(
        frame["batch"] == "B0",
        np.where(rng.random(len(frame)) < 0.8, "a", "b"),
        np.where(rng.random(len(frame)) < 0.2, "a", "b"),
    )
    info = design.detect_design(frame, "batch", control=("Metadata_Treatment", "DMSO"))
    text = " | ".join(info.warnings)
    assert "partly confounded with predicted_class" in text
    assert "Control column 'Metadata_Treatment' is not in the table." in text
    assert info.bridges and info.batches_without_controls == ("B0", "B1")
    assert design.detect_design(frame, "batch").controls_in_every_batch is None


# ---------------------------------------------------------------------------- attribution end to end


def test_between_well_only_shift_is_attributed_between_unit():
    frame = make_batches(n_batches=3, units_per_batch=3, cells_per_unit=150, unit_batch_shift=1.0, bridge=True, seed=6)
    groups = _assess(frame)
    assert groups["density"].attribution == "between-unit"
    assert groups["density"].bridge_residual < 0.01
    assert severity.grade_rank(groups["density"].grade) >= severity.grade_rank("mild")


def test_shift_present_in_the_bridge_is_technical_confirmed():
    frame = make_batches(n_batches=3, units_per_batch=3, cells_per_unit=150, shift=1.0, bridge=True, seed=7)
    groups = _assess(frame)
    assert groups["intensity:C0"].attribution == "technical-confirmed"
    assert groups["intensity:C1"].attribution == "technical-confirmed"
    assert groups["morphology"].attribution == "none" and groups["morphology"].grade == "none"
    assert "bridges B03, C03" in groups["intensity:C0"].reasons[-1]


def test_fully_confounded_design_without_bridge_is_unattributable():
    frame = make_batches(n_batches=3, units_per_batch=3, cells_per_unit=150, shift=1.0, confounded_classes=True, seed=8)
    groups = _assess(frame)
    assert groups["intensity:C0"].attribution == "unattributable"
    assert "Cramér's V 1.00" in groups["intensity:C0"].reasons[-1]


def test_unconfounded_design_without_bridge_is_technical_likely():
    frame = make_batches(n_batches=3, units_per_batch=3, cells_per_unit=150, shift=1.0, seed=9)
    assert _assess(frame)["intensity:C0"].attribution == "technical-likely"
    assert _assess(frame, biology=())["intensity:C0"].attribution == "unattributable"
