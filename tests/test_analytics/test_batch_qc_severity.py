"""Unit tests for bfs2.analytics.batch_qc.severity."""

from __future__ import annotations

from dataclasses import replace

import pytest

from bfs2.analytics.batch_qc import severity
from bfs2.analytics.batch_qc.types import BridgeStat, ConfoundingStat, DesignInfo, GroupStat, SeverityRubric

pytestmark = pytest.mark.unit

RUBRIC = SeverityRubric()


def _group(name="intensity:C0", eps2=0.2, skill=None, bridge=None, sensitive=False, **kwargs) -> GroupStat:
    bridges = ()
    if bridge is not None:
        bridges = (BridgeStat(name, "Metadata_Well", "F10", "L3.15", "L6.3", 100, 100, 5, bridge),)
    return GroupStat(
        group=name,
        kind=name.split(":")[0],
        channel=name.split(":")[1] if ":" in name else None,
        n_features=5,
        features=("a", "b"),
        eps2_median=eps2,
        classifier_skill=skill,
        bridge_residual=bridge,
        bridges=bridges,
        acquisition_sensitive=sensitive,
        **kwargs,
    )


def _design(v=None) -> DesignInfo:
    confounding = () if v is None else (ConfoundingStat("predicted_class", v, 3),)
    return DesignInfo(batch_column="batch", batches=("a", "b"), confounding=confounding)


# ---------------------------------------------------------------------------- grades


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.0, "none"),
        (0.00999, "none"),
        (0.01, "mild"),  # the lower bound of a band is inclusive
        (0.0599, "mild"),
        (0.06, "moderate"),
        (0.1399, "moderate"),
        (0.14, "severe"),
        (0.9, "severe"),
        (None, "n/a"),
        (float("nan"), "n/a"),
    ],
)
def test_grade_boundaries_are_lower_inclusive(value, expected):
    assert severity.grade(value, RUBRIC.eps2) == expected


def test_grade_rank_and_worst_grade():
    assert [severity.grade_rank(g) for g in ("none", "mild", "moderate", "severe", "n/a")] == [0, 1, 2, 3, -1]
    assert severity.worst_grade("mild", "n/a", "moderate") == "moderate"
    assert severity.worst_grade("n/a", "n/a") == "n/a"


def test_grade_group_is_the_worse_of_eps2_and_classifier_skill():
    grade, reasons = severity.grade_group(_group(eps2=0.001, skill=0.35, unit_omega2_median=0.3), RUBRIC)
    assert grade == "moderate"
    assert reasons == (
        "median eps2 0.001 is none (cut-offs 0.01/0.06/0.14)",
        "batch-classifier skill 0.35 is moderate (cut-offs 0.1/0.3/0.6)",
        "unit omega2 0.30 is moderate (cut-offs 0.1/0.25/0.5; reported, not graded)",
    )
    assert severity.grade_group(_group(eps2=0.2, skill=0.05), RUBRIC)[0] == "severe"
    assert severity.grade_group(_group(eps2=None, skill=None), RUBRIC) == ("n/a", ())


# ---------------------------------------------------------------------------- attribution


def test_attribution_technical_confirmed_when_the_bridge_shifts():
    label, why = severity.attribute_group(_group(eps2=0.15, bridge=0.16), _design(v=1.0), RUBRIC)
    assert label == "technical-confirmed"
    assert "bridge eps2 0.160 is severe (bridges F10)" in why


def test_attribution_between_unit_when_the_bridge_is_clean():
    label, why = severity.attribute_group(_group(name="density", eps2=0.04, bridge=0.004), _design(), RUBRIC)
    assert label == "between-unit"
    assert "units differ, not the imaging" in why


def test_attribution_none_without_a_shift():
    assert severity.attribute_group(_group(eps2=0.002, bridge=0.001), _design(), RUBRIC)[0] == "none"
    assert severity.attribute_group(_group(eps2=0.002), None, RUBRIC)[0] == "none"


@pytest.mark.parametrize(
    "v, expected",
    [
        (0.1, "technical-likely"),
        (0.29, "technical-likely"),
        (0.3, "unattributable"),
        (0.6, "unattributable"),
        (1.0, "unattributable"),
    ],
)
def test_attribution_without_a_bridge_depends_on_confounding(v, expected):
    assert severity.attribute_group(_group(eps2=0.2), _design(v=v), RUBRIC)[0] == expected


def test_attribution_without_a_bridge_or_biology_column_is_unattributable():
    label, why = severity.attribute_group(_group(eps2=0.2), _design(), RUBRIC)
    assert label == "unattributable"
    assert "no biology column" in why
    assert severity.attribute_group(_group(eps2=0.2), None, RUBRIC)[0] == "unattributable"


def test_rubric_overrides_change_grades_without_changing_numbers():
    groups = (_group(eps2=0.05, skill=0.2, bridge=0.012), _group(name="morphology", eps2=0.004, bridge=0.0005))
    default = severity.assess_groups(groups, _design(), RUBRIC)
    strict = severity.assess_groups(
        groups, _design(), SeverityRubric(eps2=(0.001, 0.004, 0.02), classifier_skill=(0.05, 0.1, 0.15))
    )
    assert [g.grade for g in default] == ["mild", "none"]
    assert [g.attribution for g in default] == ["technical-confirmed", "none"]
    assert [g.grade for g in strict] == ["severe", "moderate"]
    assert [g.attribution for g in strict] == ["technical-confirmed", "between-unit"]
    for before, after in zip(default, strict, strict=True):
        assert replace(before, grade="n/a", attribution="none", reasons=()) == replace(
            after, grade="n/a", attribution="none", reasons=()
        )


def test_assess_groups_is_idempotent():
    groups = severity.assess_groups((_group(eps2=0.2, bridge=0.2),), _design(), RUBRIC)
    assert severity.assess_groups(groups, _design(), RUBRIC) == groups
    assert groups[0].reasons[-1].startswith("the same unit imaged in two batches")


# ---------------------------------------------------------------------------- overall verdict


def test_overall_verdict_names_the_worst_group_and_skips_between_unit():
    groups = severity.assess_groups(
        (
            _group(name="density", eps2=0.5, skill=0.4, bridge=0.003),
            _group(name="intensity:C1", eps2=0.07, bridge=0.07),
            _group(name="intensity:C0", eps2=0.15, skill=0.8, bridge=0.2),
            _group(name="morphology", eps2=0.001, bridge=0.0),
        ),
        _design(),
        RUBRIC,
    )
    grade, group, reason = severity.overall_verdict(groups)
    assert (grade, group) == ("severe", "intensity:C0")
    assert reason == (
        "intensity:C0 is severe (technical-confirmed; median eps2 0.150, classifier skill 0.80, bridge eps2 0.200); "
        "between-unit, not counted: density"
    )


def test_a_bridge_confirmed_shift_is_never_a_clean_overall_verdict():
    # Pooled numbers graded none while the same well differs between batches (bridge eps2 0.20): a severe
    # technical shift that the recommendations offer to correct.
    groups = severity.assess_groups((_group(eps2=0.005, skill=0.05, bridge=0.2),), _design(), RUBRIC)
    assert (groups[0].grade, groups[0].attribution) == ("none", "technical-confirmed")
    assert severity.overall_verdict(groups) == (
        "severe",
        "intensity:C0",
        "intensity:C0 is severe (technical-confirmed; median eps2 0.005, classifier skill 0.05, bridge eps2 0.200)",
    )
    # The bridge eps2 is graded under the rubric the groups were graded with.
    strict = SeverityRubric(eps2=(0.15, 0.3, 0.5))
    assert severity.overall_verdict(severity.assess_groups(groups, _design(), strict), strict)[0] == "mild"


def test_a_bridge_confirmed_group_without_pooled_numbers_still_sets_the_verdict():
    # No median eps2 and no classifier skill (grade n/a), but the same well differs between batches.
    confirmed = severity.assess_groups((_group(eps2=None, bridge=0.2),), _design(), RUBRIC)
    assert (confirmed[0].grade, confirmed[0].attribution) == ("n/a", "technical-confirmed")
    assert severity.overall_verdict(confirmed) == (
        "severe",
        "intensity:C0",
        "intensity:C0 is severe (technical-confirmed; bridge eps2 0.200)",
    )
    clean = severity.assess_groups((_group(name="density", eps2=0.001),), _design(), RUBRIC)
    assert severity.overall_verdict((*clean, *confirmed))[:2] == ("severe", "intensity:C0")


def test_overall_verdict_ties_go_to_the_acquisition_sensitive_group():
    groups = severity.assess_groups(
        (_group(name="intensity:C1", eps2=0.3), _group(name="intensity:C0", eps2=0.2, sensitive=True)),
        _design(v=0.0),
        RUBRIC,
    )
    assert severity.overall_verdict(groups)[1] == "intensity:C0"


def test_overall_verdict_when_nothing_shifts_or_nothing_was_measured():
    clean = severity.assess_groups(
        (_group(eps2=0.001), _group(name="density", eps2=0.04, bridge=0.0)), _design(), RUBRIC
    )
    assert severity.overall_verdict(clean) == (
        "none",
        None,
        "no feature group shows a batch shift; between-unit, not counted: density",
    )
    empty = severity.assess_groups((_group(eps2=None),), _design(), RUBRIC)
    assert severity.overall_verdict(empty) == ("n/a", None, "no feature group could be measured")
    assert severity.overall_verdict(()) == ("n/a", None, "no feature group could be measured")
