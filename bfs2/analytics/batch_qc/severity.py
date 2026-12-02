"""Turning batch-QC numbers into grades and an attribution, under an editable rubric.

Labels read as facts, and the repo deliberately avoids hard-coded verdicts
(:func:`bfs2.classification.cross_validation.batch_effect_report` returns
none). So every label here is a pure function of numbers plus a
:class:`~bfs2.analytics.batch_qc.types.SeverityRubric`, always reported with
both: regrading under another rubric never recomputes a metric.

**Grade** of a group is the worse of its median-eps2 grade and its
batch-classifier-skill grade. Unit omega2 and PCA variance are reported, not
graded (biology dominates PCs; unit omega2 is graded separately for display).

**Attribution** of a group, in order:

1. ``technical-confirmed`` -- the bridge residual (same unit, two batches) is
   at least mild.
2. ``none`` -- no shift between batches at all.
3. ``between-unit`` -- bridges exist and are clean while the cross-batch shift
   is at least mild: the units differ (plating density, plate position), not
   the imaging. A correction would erase that difference.
4. Without a bridge, Cramér's V of batch against the biology columns decides:
   below ``confounding_v_low`` the shift is ``technical-likely``; anything else
   -- V at or above it, or no biology column to check -- is
   ``unattributable``, and automatic correction must be refused.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from bfs2.analytics.batch_qc.types import (
    GRADES,
    NOT_AVAILABLE,
    Attribution,
    DesignInfo,
    Grade,
    GroupStat,
    SeverityRubric,
)


def grade(value: float | None, thresholds: tuple[float, float, float]) -> Grade:
    """``none < t1 <= mild < t2 <= moderate < t3 <= severe``; ``n/a`` for a missing value.

    Each band includes its lower bound: a value equal to ``t1`` is mild.
    """
    if value is None or value != value:
        return NOT_AVAILABLE
    mild, moderate, severe = thresholds
    if value >= severe:
        return "severe"
    if value >= moderate:
        return "moderate"
    if value >= mild:
        return "mild"
    return "none"


def grade_rank(value: str) -> int:
    """0 for none .. 3 for severe; -1 for ``n/a``."""
    return GRADES.index(value) if value in GRADES else -1


def worst_grade(*grades: Grade) -> Grade:
    """The most severe grade; ``n/a`` only when every grade is ``n/a``."""
    graded = [g for g in grades if g in GRADES]
    return max(graded, key=grade_rank) if graded else NOT_AVAILABLE


def _fmt(thresholds: tuple[float, float, float]) -> str:
    return "/".join(f"{t:g}" for t in thresholds)


def grade_group(group: GroupStat, rubric: SeverityRubric) -> tuple[Grade, tuple[str, ...]]:
    """Grade of one group and the sentences that justify it."""
    eps2_grade = grade(group.eps2_median, rubric.eps2)
    skill_grade = grade(group.classifier_skill, rubric.classifier_skill)
    reasons = []
    if group.eps2_median is not None:
        reasons.append(f"median eps2 {group.eps2_median:.3f} is {eps2_grade} (cut-offs {_fmt(rubric.eps2)})")
    if group.classifier_skill is not None:
        reasons.append(
            f"batch-classifier skill {group.classifier_skill:.2f} is {skill_grade} "
            f"(cut-offs {_fmt(rubric.classifier_skill)})"
        )
    if group.unit_omega2_median is not None:
        reasons.append(
            f"unit omega2 {group.unit_omega2_median:.2f} is {grade(group.unit_omega2_median, rubric.unit_omega2)} "
            f"(cut-offs {_fmt(rubric.unit_omega2)}; reported, not graded)"
        )
    return worst_grade(eps2_grade, skill_grade), tuple(reasons)


def attribute_group(
    group: GroupStat,
    design: DesignInfo | None,
    rubric: SeverityRubric,
) -> tuple[Attribution, str]:
    """Attribution label of one group and the sentence that justifies it."""
    shift, _ = grade_group(group, rubric)
    bridge_grade = grade(group.bridge_residual, rubric.eps2)
    has_bridge = group.bridge_residual is not None
    if has_bridge and grade_rank(bridge_grade) >= grade_rank("mild"):
        units = ", ".join(sorted({b.unit for b in group.bridges if b.eps2_median is not None}))
        return (
            "technical-confirmed",
            f"the same unit imaged in two batches still differs: bridge eps2 {group.bridge_residual:.3f} "
            f"is {bridge_grade} (bridges {units})",
        )
    if grade_rank(shift) < grade_rank("mild"):
        return "none", "no shift between batches at the current cut-offs"
    if has_bridge:
        return (
            "between-unit",
            f"bridge units agree (eps2 {group.bridge_residual:.3f}, {bridge_grade}) while batches differ ({shift}): "
            "the units differ, not the imaging; correcting would erase that difference",
        )
    max_v = design.max_cramers_v if design is not None else None
    if max_v is None:
        return (
            "unattributable",
            "no bridge unit and no biology column to rule out confounding; the shift cannot be attributed",
        )
    if max_v < rubric.confounding_v_low:
        return (
            "technical-likely",
            f"no bridge unit, but batch is not confounded with biology (Cramér's V {max_v:.2f} < "
            f"{rubric.confounding_v_low:g})",
        )
    return (
        "unattributable",
        f"no bridge unit and batch is confounded with biology (Cramér's V {max_v:.2f} >= {rubric.confounding_v_low:g})",
    )


def assess_groups(
    groups: Iterable[GroupStat],
    design: DesignInfo | None,
    rubric: SeverityRubric,
) -> tuple[GroupStat, ...]:
    """Each group with its grade, attribution and reasons set; numbers unchanged."""
    assessed: list[GroupStat] = []
    for group in groups:
        group_grade, reasons = grade_group(group, rubric)
        attribution, why = attribute_group(group, design, rubric)
        assessed.append(replace(group, grade=group_grade, attribution=attribution, reasons=(*reasons, why)))
    return tuple(assessed)


def overall_verdict(groups: Iterable[GroupStat], rubric: SeverityRubric | None = None) -> tuple[Grade, str | None, str]:
    """``(grade, group, reason)`` of the worst group that could be an acquisition effect.

    ``between-unit`` groups are left out: their difference is between the
    samples, not the batches. A ``technical-confirmed`` group counts at least
    its bridge-eps2 grade under ``rubric`` (default :class:`SeverityRubric`):
    the same unit differing between batches is a shift even when the pooled
    numbers are graded none. Ties go to an acquisition-sensitive group (its
    channel setting differs between batches), then to the larger median eps2.
    Pass groups from :func:`assess_groups`, and the rubric they were graded with.
    """
    rubric = rubric or SeverityRubric()

    def verdict_grade(group: GroupStat) -> Grade:
        if group.attribution != "technical-confirmed":
            return group.grade
        return worst_grade(group.grade, grade(group.bridge_residual, rubric.eps2))

    # A confirmed group with no pooled numbers (grade n/a) still counts by its bridge residual.
    graded = [g for g in groups if verdict_grade(g) in GRADES]
    if not graded:
        return NOT_AVAILABLE, None, "no feature group could be measured"
    excluded = [g.group for g in graded if g.attribution == "between-unit"]
    candidates = [g for g in graded if g.attribution != "between-unit"]
    note = f"; between-unit, not counted: {', '.join(excluded)}" if excluded else ""
    if not candidates or all(grade_rank(verdict_grade(g)) == 0 for g in candidates):
        return "none", None, "no feature group shows a batch shift" + note
    worst = max(candidates, key=lambda g: (grade_rank(verdict_grade(g)), g.acquisition_sensitive, g.eps2_median or 0.0))
    numbers = []
    if worst.eps2_median is not None:
        numbers.append(f"median eps2 {worst.eps2_median:.3f}")
    if worst.classifier_skill is not None:
        numbers.append(f"classifier skill {worst.classifier_skill:.2f}")
    if worst.bridge_residual is not None:
        numbers.append(f"bridge eps2 {worst.bridge_residual:.3f}")
    worst_verdict = verdict_grade(worst)
    reason = f"{worst.group} is {worst_verdict} ({worst.attribution}; {', '.join(numbers)}){note}"
    return worst_verdict, worst.group, reason


__all__ = [
    "assess_groups",
    "attribute_group",
    "grade",
    "grade_group",
    "grade_rank",
    "overall_verdict",
    "worst_grade",
]
