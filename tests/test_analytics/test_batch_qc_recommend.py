"""Unit tests for bfs2.analytics.batch_qc.recommend: rules, candidates and the evaluation loop."""

from __future__ import annotations

import json
import shlex
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from batch_qc_synth import INTENSITY_C0, make_batches

pytest.importorskip("sklearn")

from bfs2.analytics.batch_qc import recommend as rec  # noqa: E402
from bfs2.analytics.batch_qc.engine import run_batch_qc  # noqa: E402
from bfs2.analytics.batch_qc.types import (  # noqa: E402
    BatchQCReport,
    BridgeStat,
    CompletenessStat,
    ConfoundingStat,
    DesignInfo,
    FeatureStat,
    GroupStat,
    Recommendation,
    SegmentationDrift,
    SeverityRubric,
    UnitOutlier,
)

pytestmark = pytest.mark.unit

RUBRIC = SeverityRubric()
C0 = ("int_a_C0_nuclei", "int_b_C0_nuclei", "int_c_C0_nuclei")


@pytest.fixture(autouse=True)
def _powershell_commands(monkeypatch):
    """Commands are quoted for the shell of the machine that prints them; pin it so every OS checks one form."""
    monkeypatch.setattr(rec, "COMMAND_SHELL", "powershell")


def _ids(report: BatchQCReport) -> list[str]:
    return [r.id for r in report.recommendations]


def _by_id(report: BatchQCReport, rec_id: str) -> Recommendation:
    return next(r for r in report.recommendations if r.id == rec_id)


def _with_columns(frame: pd.DataFrame, **per_batch: dict[str, object]) -> pd.DataFrame:
    """Add one batch-level column per keyword: ``{batch: value}``."""
    out = frame.copy()
    for column, mapping in per_batch.items():
        out[column] = out["batch"].map(mapping)
    return out


def _group(
    name: str = "intensity:C0",
    *,
    grade: str = "severe",
    attribution: str = "technical-confirmed",
    features: tuple[str, ...] = C0,
    eps2: float | None = 0.2,
    skill: float | None = 0.5,
    bridge: float | None = 0.15,
    sensitive: bool = False,
) -> GroupStat:
    bridges = () if bridge is None else (BridgeStat(name, "Metadata_Well", "F10", "a", "b", 200, 200, 3, bridge),)
    return GroupStat(
        group=name,
        kind=name.split(":")[0],
        channel=name.split(":")[1] if ":" in name else None,
        n_features=len(features),
        features=features,
        eps2_median=eps2,
        bridge_residual=bridge,
        bridges=bridges,
        classifier_skill=skill,
        ilisi=0.4,
        acquisition_sensitive=sensitive,
        grade=grade,
        attribution=attribution,
    )


def _feature(name: str, medians=(100.0, 150.0, 200.0), multiplicative: bool = False) -> FeatureStat:
    batches = ("a", "b", "c")
    return FeatureStat(
        feature=name,
        group="intensity:C0",
        n=900,
        eps2=0.2,
        rsmd=1.0,
        ks_max=0.3,
        log2_median_ratio=1.0,
        median_shift_mad=1.0,
        scale_ratio=1.2,
        multiplicative=multiplicative,
        batch_n=dict.fromkeys(batches, 300),
        batch_median=dict(zip(batches, medians, strict=True)),
        batch_mad=dict.fromkeys(batches, 10.0),
    )


def _report(
    groups=(),
    *,
    design: DesignInfo | None = None,
    features=None,
    completeness=(),
    batch_n=None,
    segmentation=None,
    params=None,
    batches=("a", "b", "c"),
) -> BatchQCReport:
    groups = tuple(groups) or (_group(),)
    if features is None:
        features = tuple(_feature(f) for g in groups for f in g.features)
    return BatchQCReport(
        batch_column="batch",
        batches=batches,
        rubric=RUBRIC,
        overall_grade="severe",
        overall_group=groups[0].group,
        overall_reason="test",
        batch_n=batch_n or dict.fromkeys(batches, 300),
        groups=groups,
        features=tuple(features),
        completeness=tuple(completeness),
        design=design or DesignInfo(batch_column="batch", batches=batches),
        segmentation=segmentation,
        params=params or {},
    )


def _evaluation(method: str, group: str = "intensity:C0", **kwargs) -> rec.CorrectionEvaluation:
    defaults = {
        "columns": C0,
        "before": {"bridge_residual": 0.15, "classifier_skill": 0.5, "ilisi": 0.4, "eps2_median": 0.2},
        "after": {"bridge_residual": 0.004, "classifier_skill": 0.02, "ilisi": 0.8, "eps2_median": 0.0},
        "resolved": True,
        "improved": True,
        "rank": 1,
    }
    defaults.update(kwargs)
    return rec.CorrectionEvaluation(method=method, group=group, **defaults)


def _mixture(seed: int = 0, n: int = 1500, frac: float = 0.5, offset: float = 4.0, wells: int = 6) -> pd.DataFrame:
    """Batch B carries a bright technical subpopulation batch A lacks (a shape mismatch), one bridge well.

    The features share one latent value, so a per-feature quantile map also
    aligns their joint distribution; a per-batch robust z instead shifts B's
    main population off A's, the denoised-chain robust-z regression in miniature.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for batch, sub in (("A", 0.0), ("B", frac)):
        is_sub = rng.random(n) < sub
        unit = np.arange(n) % wells
        first_well = 0 if batch == "A" else wells - 1
        data: dict[str, object] = {
            "batch": batch,
            "scene_key": [f"S{u}" for u in unit],
            "Metadata_Well": [f"W{first_well + u:02d}" for u in unit],
            "object_id": np.arange(n),
        }
        latent = rng.standard_normal(n)
        for feature in ("gpu_int_mean_C0_nuclei", "gpu_int_median_C0_nuclei", "gpu_int_p90_C0_nuclei"):
            data[feature] = 100 + 10 * (0.95 * latent + 0.3 * rng.standard_normal(n) + offset * is_sub)
        frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------- end to end on synthetic symptoms


def test_recommend_on_clean_data_says_no_correction_is_needed():
    report = run_batch_qc(make_batches(cells_per_unit=150), batch_column="batch")
    assert [(r.id, r.action_kind) for r in report.recommendations] == [("none", "none")]
    assert "No feature group needs a correction" in report.recommendations[0].plain_text


def test_location_shift_confirmed_by_a_bridge_recommends_robust_z_with_its_numbers():
    report = run_batch_qc(make_batches(shift=1.0, bridge=True, cells_per_unit=150), batch_column="batch")
    correction = _by_id(report, "correct:intensity:C0")
    assert correction.action_kind == "correct"
    assert correction.method == "robust_z"
    best = correction.evidence["evaluations"][0]
    assert best["method"] == "robust_z" and best["rank"] == 1
    before, after = best["before"]["bridge_residual"], best["after"]["bridge_residual"]
    assert after < 0.01 < before
    assert f"bridge eps2 {before:.3f} -> {after:.3f}" in correction.plain_text
    assert f"bridge eps2 {report.groups[0].bridge_residual:.3f}" in correction.plain_text
    assert "(x - batch median) / (1.4826 x batch MAD)" in correction.plain_text
    assert correction.cli.startswith('bfs batch_correct "<project roots>" --method robust_z --group intensity:C0')
    assert list(correction.params["columns"]) == list(INTENSITY_C0)
    # Morphology and density did not move: nothing about them is recommended.
    assert not any(r.id.endswith(("morphology", "density")) for r in report.recommendations)


def test_gain_with_a_differing_laser_setting_recommends_a_ratio_and_names_the_setting():
    frame = _with_columns(
        make_batches(gain=1.6, bridge=True, technical_channels=("C0",), cells_per_unit=150),
        Metadata_Ch0_LaserPower={"B0": 3.15, "B1": 6.3, "B2": 12.6},
        Metadata_Ch1_LaserPower={"B0": 40.7, "B1": 40.7, "B2": 40.6},
    )
    report = run_batch_qc(frame, batch_column="batch")
    correction = _by_id(report, "correct:intensity:C0")
    assert correction.method == "ratio_median"
    assert "Ch0 LaserPower 3.15 (B0), 6.3 (B1), 12.6 (B2)" in correction.plain_text
    assert "the signature of a gain" in correction.plain_text
    assert "divide each cell's value by its batch's median" in correction.plain_text
    # C1 kept its setting and did not move.
    assert "correct:intensity:C1" not in _ids(report)


def test_shape_mismatch_ranks_robust_z_below_a_correction_that_keeps_batches_mixed():
    report = run_batch_qc(_mixture(), batch_column="batch")
    correction = _by_id(report, "correct:intensity:C0")
    evaluations = {e["method"]: e for e in correction.evidence["evaluations"]}
    robust = evaluations["robust_z"]
    assert any("iLISI fell" in h for h in robust["harms"])
    assert robust["after"]["ilisi"] < robust["before"]["ilisi"] - rec.MIXING_TOLERANCE
    assert evaluations["quantile"]["harms"] == []
    assert evaluations["quantile"]["rank"] < robust["rank"]
    assert correction.method == "quantile"
    assert any("Rejected: robust_z (iLISI fell" in c for c in correction.caveats)


@pytest.mark.parametrize("bridge", [False, True])
def test_a_fully_confounded_design_yields_only_design_recommendations(bridge):
    frame = make_batches(shift=1.0, confounded_classes=True, bridge=bridge, cells_per_unit=150)
    report = run_batch_qc(frame, batch_column="batch")
    assert rec.correction_candidates(report) == ()
    assert rec.protected_covariates(report) == ()  # V = 1: nothing left to protect
    kinds = {r.action_kind for r in report.recommendations}
    assert "correct" not in kinds
    confounded = _by_id(report, "design:confounded")
    assert confounded.action_kind == "design"
    assert "Cramér's V 1.00" in confounded.plain_text
    assert "image one control or reference well in every session" in confounded.plain_text


def test_no_bridge_and_no_biology_column_is_unattributable_and_not_corrected():
    frame = make_batches(shift=1.0, cells_per_unit=150).drop(columns="predicted_class")
    report = run_batch_qc(frame, batch_column="batch")
    assert {g.attribution for g in report.groups if g.kind == "intensity"} == {"unattributable"}
    assert "correct" not in {r.action_kind for r in report.recommendations}
    assert "cannot be attributed to imaging" in _by_id(report, "design:confounded").plain_text


def test_no_bridge_but_unconfounded_biology_is_technical_likely_and_corrected_with_a_caveat():
    report = run_batch_qc(make_batches(shift=1.0, cells_per_unit=150), batch_column="batch")
    correction = _by_id(report, "correct:intensity:C0")
    assert report.groups[0].attribution == "technical-likely"
    assert "batch is not confounded with biology" in correction.plain_text
    assert any("inferred, not confirmed" in c for c in correction.caveats)


def test_between_unit_shift_is_reported_and_never_corrected():
    frame = make_batches(unit_batch_shift=1.0, unit_sd=0.3, bridge=True, cells_per_unit=150)
    report = run_batch_qc(frame, batch_column="batch")
    between = [r for r in report.recommendations if r.id.startswith("between_unit:")]
    assert {r.id for r in between} >= {"between_unit:density", "between_unit:morphology"}
    assert all(r.action_kind == "none" for r in between)
    assert "Do not correct it" in between[0].plain_text
    assert "correct" not in {r.action_kind for r in report.recommendations}
    assert rec.correction_candidates(report) == ()


def test_differing_feature_chain_triggers_the_processing_recommendation():
    frame = make_batches(shift=1.0, bridge=True, cells_per_unit=150)
    differing = _with_columns(frame, Metadata_FeatureChain={"B0": "BR_Crop", "B1": "BR_Crop", "B2": "BR_Denoised_Crop"})
    report = run_batch_qc(differing, batch_column="batch", evaluate=False)
    processing = _by_id(report, "processing:differs")
    assert processing.action_kind == "reprocess"
    assert "BR_Crop in B0, B1; BR_Denoised_Crop in B2" in processing.plain_text
    same = _with_columns(frame, Metadata_FeatureChain=dict.fromkeys(("B0", "B1", "B2"), "BR_Crop"))
    assert "processing:differs" not in _ids(run_batch_qc(same, batch_column="batch", evaluate=False))


def test_a_shift_on_a_denoised_chain_with_unchanged_settings_points_at_denoising():
    frame = _with_columns(
        make_batches(shift=1.0, bridge=True, technical_channels=("C1",), cells_per_unit=150),
        Metadata_Ch1_LaserPower={"B0": 40.7, "B1": 40.7, "B2": 40.6},
        Metadata_FeatureChain=dict.fromkeys(("B0", "B1", "B2"), "BROffsetCorrected_Denoised_Crop"),
    )
    report = run_batch_qc(frame, batch_column="batch", evaluate=False, projects=["P/a", "P/b"])
    check = _by_id(report, "processing:denoised_chain")
    assert "Channel C1's acquisition settings are the same in every batch" in check.plain_text
    assert "(BROffsetCorrected_Crop)" in check.plain_text
    assert check.cli == (
        'bfs qc_report P/a --project_roots "P/a;P/b" --qc_chain BROffsetCorrected_Crop --qc_batch_columns batch '
        "--qc_biology_columns predicted_class --qc_unit_column scene_key --qc_bridge_column Metadata_Well "
        '--qc_max_cells_per_batch 3000 --qc_seed 0 --qc_eps2_thresholds "0.01,0.06,0.14" '
        '--qc_unit_omega2_thresholds "0.1,0.25,0.5" --qc_classifier_skill_thresholds "0.1,0.3,0.6" '
        "--qc_candidate_corrections none"
    )
    assert any("may come from denoising" in c for c in _by_id(report, "correct:intensity:C1").caveats)

    raw = frame.assign(Metadata_FeatureChain="BROffsetCorrected_Crop")
    assert "processing:denoised_chain" not in _ids(run_batch_qc(raw, batch_column="batch", evaluate=False))


def test_black_reference_mismatch_names_each_batch_and_a_missing_one():
    frame = _with_columns(
        make_batches(cells_per_unit=150),
        Metadata_BlackReference={"B0": "(none)", "B1": "br_20251119", "B2": "br_20251118"},
    )
    report = run_batch_qc(frame, batch_column="batch", evaluate=False)
    black = _by_id(report, "processing:black_reference")
    assert "(none) in B0; br_20251119 in B1; br_20251118 in B2" in black.plain_text
    assert "B0 ran with no black reference at all" in black.plain_text
    assert black.evidence["black_reference"] == {"B0": "(none)", "B1": "br_20251119", "B2": "br_20251118"}
    same = frame.assign(Metadata_BlackReference="br_20251119")
    assert "processing:black_reference" not in _ids(run_batch_qc(same, batch_column="batch", evaluate=False))


def test_an_unknown_black_reference_is_not_reported_as_no_black_reference():
    # bfs2.io.batch_metadata leaves the value missing when no source records it: unknown, not "(none)".
    def black_reference(values: dict[str, object]) -> Recommendation | None:
        recs = rec.recommend(_report(), {"Metadata_BlackReference": values})
        return next((r for r in recs if r.id == "processing:black_reference"), None)

    differs = black_reference({"a": None, "b": "br_1", "c": "br_2"})
    assert "ran with no black reference" not in differs.plain_text
    assert "names the black reference of a: check its provenance" in differs.plain_text
    assert "different black references: br_1 in b; br_2 in c." in differs.plain_text
    assert differs.evidence["black_reference"] == {"a": "(unknown)", "b": "br_1", "c": "br_2"}
    one_known = black_reference({"a": "", "b": "br_1", "c": "br_1"})
    assert one_known.title == "Black reference unknown for some batches"
    assert "different black references" not in one_known.plain_text
    assert "names the black reference of a: check its provenance" in one_known.plain_text
    assert black_reference(dict.fromkeys("abc")) is None


def test_a_batch_the_metadata_does_not_name_has_an_unknown_black_reference():
    recs = rec.recommend(_report(), {"Metadata_BlackReference": {"a": "br_1"}})
    black = next(r for r in recs if r.id == "processing:black_reference")
    assert black.title == "Black reference unknown for some batches"
    assert "names the black reference of b, c: check its provenance" in black.plain_text
    assert black.evidence["black_reference"] == {"a": "br_1", "b": "(unknown)", "c": "(unknown)"}


def test_reprocess_commands_write_into_the_project_not_the_working_directory():
    # bfs batch writes to ./project unless --output_dir names the project being repaired.
    suspect = CompletenessStat(
        C0[0], {"a": 0.0, "b": 1.0, "c": 0.0}, dict.fromkeys("abc", 0.0), flags=("missing_in:b",)
    )
    drift = SegmentationDrift(
        "scene_key",
        dict.fromkeys("abc", 5),
        {"a": 380.0, "b": 424.0, "c": 530.0},
        0.08,
        (UnitOutlier("c", "S3", 1203, 4.0),),
    )
    report = _report(completeness=(suspect,), segmentation=drift)
    recs = {
        r.id: r for r in rec.recommend(report, {"Metadata_BlackReference": {"a": "br_1", "b": "br_2", "c": "br_2"}})
    }
    expected = {
        "processing:black_reference": "preprocess,segment,features",
        "processing:suspect_features": "features",
        "segmentation:drift": "segment,features",
    }
    for rec_id, stages in expected.items():
        assert recs[rec_id].cli == (
            'bfs batch "<project>/configs/processing_parameters.csv" "<project>/paths_csv/<file list>.csv" '
            f'--output_dir "<project>" --stages {stages} --force'
        )


def test_control_rows_in_every_batch_make_the_corrections_control_based():
    frame = make_batches(shift=1.0, cells_per_unit=150).drop(columns="predicted_class")
    frame["Metadata_Treatment"] = np.where(frame["scene_key"] == "S0", "DMSO", "drug")
    report = run_batch_qc(frame, batch_column="batch", control=("Metadata_Treatment", "DMSO"))
    methods = {c.method for c in rec.correction_candidates(report)}
    assert "control_robust_z" in methods and "robust_z" not in methods
    correction = _by_id(report, "correct:intensity:C0")
    assert correction.method == "control_robust_z"
    assert correction.params["control_label"] == "DMSO"
    assert "--control_column Metadata_Treatment --control_label DMSO" in correction.cli


# ---------------------------------------------------------------------------- rules on constructed reports


def test_processing_suspects_are_reported_and_never_corrected():
    completeness = (
        CompletenessStat(C0[0], {"a": 0.0, "b": 1.0, "c": 0.0}, dict.fromkeys("abc", 0.0), flags=("missing_in:b",)),
        CompletenessStat("cp_only_in_a_C0", {"a": 0.0, "b": 1.0, "c": 1.0}, {}, flags=("missing_in:b", "missing_in:c")),
    )
    report = _report(completeness=completeness)
    suspect = next(r for r in rec.recommend(report) if r.id == "processing:suspect_features")
    assert "2 missing in a batch (b, c)" in suspect.plain_text
    assert f"1 of them are among the scored features, e.g. {C0[0]}" in suspect.plain_text
    assert rec.do_not_correct(report) == {C0[0]: ("missing_in:b",)}
    assert all(C0[0] not in c.columns for c in rec.correction_candidates(report))


def test_zero_inflated_features_are_listed_under_do_not_normalise():
    stat = CompletenessStat(C0[1], dict.fromkeys("abc", 0.0), {"a": 0.3, "b": 0.0, "c": 0.0}, flags=("zero_inflated",))
    report = _report(completeness=(stat,))
    zero = next(r for r in rec.recommend(report) if r.id == "processing:zero_inflated")
    assert zero.title == "Do not normalise 1 zero-inflated features"
    assert f"{C0[1]}: a 30%, b 0%, c 0%" in zero.plain_text
    assert all(C0[1] not in c.columns for c in rec.correction_candidates(report))


def test_a_correction_command_corrects_exactly_the_recommended_columns():
    stat = CompletenessStat(C0[1], dict.fromkeys("abc", 0.0), {"a": 0.3, "b": 0.0, "c": 0.0}, flags=("zero_inflated",))
    correction = next(r for r in rec.recommend(_report(completeness=(stat,))) if r.action_kind == "correct")
    assert list(correction.params["columns"]) == [C0[0], C0[2]]
    # --group intensity:C0 alone would correct all three; the command leaves the zero-inflated one out.
    assert correction.cli.endswith(f"--group intensity:C0 --batch_column batch --exclude_columns {C0[1]}")


def test_batches_below_the_minimum_size_are_refused():
    report = _report(batch_n={"a": 12, "b": 300, "c": 300})
    small = next(r for r in rec.recommend(report) if r.id == "design:small_batches")
    assert small.action_kind == "design"
    assert "a (12 cells) has fewer than 30 cells" in small.plain_text


def test_segmentation_drift_fires_on_a_morphology_bridge_shift_and_on_outliers():
    morphology = _group("morphology", features=("gpu_volume_um3_C0_nuclei",), bridge=0.08)
    drift = SegmentationDrift(
        unit_column="scene_key",
        batch_units=dict.fromkeys("abc", 5),
        batch_median_count={"a": 380.0, "b": 424.0, "c": 530.0},
        count_eps2=0.08,
        outliers=(UnitOutlier("c", "S3", 1203, 4.0),),
        volume_column="gpu_volume_um3_C0_nuclei",
        batch_median_volume={"a": 870.0, "b": 840.0, "c": 726.0},
        batch_volume_missing_rate={"a": 0.0, "b": 0.0, "c": 0.23},
    )
    seg = next(r for r in rec.recommend(_report([morphology], segmentation=drift)) if r.id == "segmentation:drift")
    assert seg.action_kind == "reprocess"
    assert "morphology features differ between batches (bridge eps2 0.080" in seg.plain_text
    assert "S3 of c (1203 objects, robust z +4.0)" in seg.plain_text
    assert "c 23%" in seg.plain_text
    assert "cannot repair masks" in seg.plain_text
    # A technical morphology shift is never offered a feature correction.
    assert rec.correction_candidates(_report([morphology], segmentation=drift)) == ()


def test_harmony_is_an_opt_in_gpl_recommendation_and_is_never_imported(monkeypatch):
    monkeypatch.delitem(sys.modules, "harmonypy", raising=False)
    residual = _evaluation("robust_z", after={"bridge_residual": 0.004, "classifier_skill": 0.35, "ilisi": 0.6})
    recs = rec.recommend(_report(), evaluations=[residual])
    harmony = next(r for r in recs if r.id == "harmony:opt_in")
    assert harmony.method == "harmony" and harmony.action_kind == "correct"
    assert "GPL-3.0" in harmony.caveats[0] and "bfs2[harmony]" in harmony.caveats[0]
    assert harmony.cli == "bfs profile <project> --prof_corrections=mad,harmony"
    assert "intensity:C0 skill 0.35 after robust_z" in harmony.plain_text
    assert "harmonypy" not in sys.modules
    unverified = next(r for r in rec.recommend(_report()) if r.id == "harmony:opt_in")
    assert "intensity:C0 skill 0.50 before correction" in unverified.plain_text
    two_batches = _report(batches=("a", "b"))
    assert not any(r.id == "harmony:opt_in" for r in rec.recommend(two_batches, evaluations=[residual]))
    mixed = _evaluation("robust_z")
    assert not any(r.id == "harmony:opt_in" for r in rec.recommend(_report(), evaluations=[mixed]))


def test_no_safe_correction_when_every_candidate_does_harm():
    harmed = [
        _evaluation("robust_z", harms=("iLISI fell 0.51 -> 0.17 (batches less mixed)",), rank=1),
        _evaluation("quantile", harms=("batch-classifier skill rose 0.41 -> 0.57",), rank=2),
    ]
    recs = rec.recommend(_report(), evaluations=harmed)
    blocked = next(r for r in recs if r.id == "no_safe_correction:intensity:C0")
    assert blocked.action_kind == "reprocess"
    assert "robust_z: iLISI fell 0.51 -> 0.17" in blocked.plain_text
    # No correction at all -- not even Harmony: the advice is an upstream fix.
    assert not any(r.action_kind == "correct" for r in recs)


def test_without_evaluations_a_correction_is_recommended_by_symptom_and_marked_unverified():
    report = _report([_group(sensitive=True)], features=[_feature(f, multiplicative=True) for f in C0])
    correction = next(r for r in rec.recommend(report) if r.id == "correct:intensity:C0")
    assert correction.method == "ratio_median"
    assert "Not verified" in correction.plain_text
    assert any(c.startswith("Alternatives to evaluate: robust_z") for c in correction.caveats)


def test_a_run_restricted_to_corrections_that_do_not_apply_offers_none_of_the_others():
    # bfs qc_report --qc_candidate_corrections combat, no biology covariate to protect: nothing was tried.
    report = _report(params={"evaluate": True, "candidate_corrections": ["combat"]})
    assert "combat" not in {c.method for c in rec.correction_candidates(report)}
    recs = rec.recommend(report)
    assert not any(r.id.startswith("correct:") for r in recs)
    refused = next(r for r in recs if r.id == "no_allowed_correction:intensity:C0")
    assert refused.action_kind == "reprocess"
    assert "allowed to try combat, and none of them applies" in refused.plain_text
    assert refused.evidence["applicable_corrections"] == ["robust_z", "quantile"]
    # An allowed candidate that applies is the one offered, by symptom when it was not measured.
    allowed = rec.recommend(_report(params={"evaluate": True, "candidate_corrections": ["quantile"]}))
    assert next(r for r in allowed if r.id == "correct:intensity:C0").method == "quantile"
    # A run that tried nothing at all still recommends by symptom.
    assert next(r for r in rec.recommend(_report()) if r.id == "correct:intensity:C0").method == "robust_z"


def test_harmony_is_not_offered_for_a_group_none_of_the_runs_corrections_apply_to():
    # --qc_candidate_corrections combat with no covariate: nothing was measured, so Harmony's "before
    # correction" skill would answer a question the run never asked; the advice is to measure robust_z first.
    refused = rec.recommend(_report(params={"evaluate": True, "candidate_corrections": ["combat"]}))
    assert "no_allowed_correction:intensity:C0" in {r.id for r in refused}
    assert not any(r.id == "harmony:opt_in" for r in refused)
    nothing = rec.recommend(_report(params={"evaluate": True, "candidate_corrections": []}))
    assert not any(r.id == "harmony:opt_in" for r in nothing)
    # An allowed correction that applies but was not measured, and a run that recorded no list, keep it.
    for params in ({"evaluate": True, "candidate_corrections": ["quantile"]}, {}):
        harmony = next(r for r in rec.recommend(_report(params=params)) if r.id == "harmony:opt_in")
        assert "intensity:C0 skill 0.50 before correction" in harmony.plain_text


def test_every_candidate_of_a_group_is_measured_on_the_same_columns():
    # Two background-subtracted C0 features have negative medians, so ratio_median can correct only the
    # other three; measured on those alone it ranked first while the two kept their full shift.
    frame = _with_columns(
        make_batches(gain=1.6, bridge=True, technical_channels=("C0",), cells_per_unit=150),
        Metadata_Ch0_LaserPower={"B0": 3.15, "B1": 6.3, "B2": 12.6},
    )
    rng = np.random.default_rng(1)
    for name in ("gpu_int_bgsub_mean_C0_nuclei", "gpu_int_bgsub_median_C0_nuclei"):
        frame[name] = -50 + 10 * rng.standard_normal(len(frame)) + 15 * frame["batch"].str[1].astype(int)
    report = run_batch_qc(frame, batch_column="batch")
    correction = _by_id(report, "correct:intensity:C0")
    evaluations = {e["method"]: e for e in correction.evidence["evaluations"]}
    ratio, robust = evaluations["ratio_median"], evaluations["robust_z"]
    assert len(ratio["columns"]) == 3 and len(robust["columns"]) == 5
    assert all(e["before"] == robust["before"] for e in evaluations.values())
    assert ratio["after"]["classifier_skill"] > robust["after"]["classifier_skill"]
    assert robust["rank"] < ratio["rank"] and correction.method == "robust_z"


def test_a_run_restricted_to_one_correction_measures_every_column_of_its_group():
    # bfs qc_report --qc_candidate_corrections ratio_median tries only the ratio, which corrects 3 of the 5
    # C0 columns; measured on those 3 the batches looked fully mixed while the other 2 kept their shift.
    frame = _with_columns(
        make_batches(gain=1.6, bridge=True, technical_channels=("C0",), cells_per_unit=150),
        Metadata_Ch0_LaserPower={"B0": 3.15, "B1": 6.3, "B2": 12.6},
    )
    rng = np.random.default_rng(1)
    for name in ("gpu_int_bgsub_mean_C0_nuclei", "gpu_int_bgsub_median_C0_nuclei"):
        frame[name] = -50 + 10 * rng.standard_normal(len(frame)) + 15 * frame["batch"].str[1].astype(int)
    report = run_batch_qc(frame, batch_column="batch", evaluate=False)
    c0 = [c for c in rec.correction_candidates(report) if c.group == "intensity:C0"]
    ratio = [c for c in c0 if c.method == "ratio_median"]
    assert len(ratio[0].columns) == 3 and max(len(c.columns) for c in c0) == 5
    (restricted,) = rec.evaluate_corrections(frame, report, ratio)
    full = next(e for e in rec.evaluate_corrections(frame, report, c0) if e.method == "ratio_median")
    assert (restricted.before, restricted.after) == (full.before, full.after)
    assert restricted.after["classifier_skill"] > 0.5, "the two uncorrected columns still separate the batches"


def test_candidates_follow_the_symptoms():
    plain = rec.correction_candidates(_report())
    assert [c.method for c in plain] == ["robust_z", "quantile"]

    gain = _report([_group(sensitive=True)])
    assert [c.method for c in rec.correction_candidates(gain)][0] == "ratio_median"
    negative = _report([_group(sensitive=True)], features=[_feature(f, medians=(-1.0, 2.0, 3.0)) for f in C0])
    assert "ratio_median" not in {c.method for c in rec.correction_candidates(negative)}

    design = DesignInfo(
        batch_column="batch",
        batches=("a", "b", "c"),
        confounding=(ConfoundingStat("predicted_class", 0.1, 2),),
        control_column="Metadata_Treatment",
        control_label="DMSO",
    )
    multivariate = _report([_group(eps2=0.005, skill=0.5)], design=design)
    assert rec.protected_covariates(multivariate) == ("predicted_class",)
    candidates = {c.method: c for c in rec.correction_candidates(multivariate)}
    assert candidates["combat"].covariates == ("predicted_class",)
    assert candidates["sphering"].use_controls
    assert "control_robust_z" in candidates


def test_partly_confounded_biology_is_a_caveat_and_is_protected_by_combat():
    design = DesignInfo(
        batch_column="batch", batches=("a", "b", "c"), confounding=(ConfoundingStat("predicted_class", 0.5, 3),)
    )
    report = _report(design=design)
    assert any(c.method == "combat" for c in rec.correction_candidates(report))
    correction = next(r for r in rec.recommend(report) if r.id == "correct:intensity:C0")
    assert any("partly confounded with predicted_class (Cramér's V 0.50" in c for c in correction.caveats)


def test_a_failing_candidate_is_recorded_not_raised():
    frame = make_batches(shift=1.0, bridge=True, cells_per_unit=150)
    report = run_batch_qc(frame, batch_column="batch", evaluate=False)
    candidates = [
        rec.CorrectionCandidate("no_such_method", "intensity:C0", INTENSITY_C0),
        rec.CorrectionCandidate("robust_z", "intensity:C0", INTENSITY_C0),
    ]
    evaluations = rec.evaluate_corrections(frame, report, candidates)
    assert [e.method for e in evaluations] == ["robust_z", "no_such_method"]
    failed = evaluations[1]
    assert failed.error.startswith("ValueError") and "no_such_method" in failed.error
    assert failed.rank is None and not failed.recommendable
    assert evaluations[0].rank == 1 and evaluations[0].recommendable
    # A wrong biology column is the caller's mistake, not a candidate's: it raises.
    with pytest.raises(KeyError, match="Biology column 'treatment'"):
        rec.evaluate_corrections(frame, report, candidates, biology_column="treatment")


def test_evaluation_keeps_the_biology_column_within_tolerance():
    frame = make_batches(shift=1.0, bridge=True, cells_per_unit=150)
    report = run_batch_qc(frame, batch_column="batch", evaluate=False)
    candidates = [rec.CorrectionCandidate("robust_z", "intensity:C0", INTENSITY_C0)]
    (evaluation,) = rec.evaluate_corrections(frame, report, candidates, biology_column="predicted_class")
    # Per-batch robust z is monotone within a batch, so within-batch separation is unchanged.
    assert evaluation.before["biology_eps2"] == pytest.approx(evaluation.after["biology_eps2"])
    assert evaluation.harms == ()


def test_evaluation_measures_before_and_after_on_the_same_sample():
    frame = make_batches(shift=1.0, bridge=True, cells_per_unit=150)
    report = run_batch_qc(frame, batch_column="batch", evaluate=False)
    candidates = [rec.CorrectionCandidate("robust_z", "intensity:C0", INTENSITY_C0)]
    (first,) = rec.evaluate_corrections(frame, report, candidates)
    (again,) = rec.evaluate_corrections(frame, report, candidates)
    assert first.before == again.before and first.after == again.after
    assert first.residual_metric == "bridge_residual"
    assert first.before["eps2_median"] > 0.14 > 0.01 > first.after["eps2_median"]
    assert first.resolved and first.improved and first.harms == ()


def test_biology_separation_change_beyond_the_tolerance_is_a_harm():
    harms = rec._harms(
        {"biology_eps2": 0.20, "classifier_skill": 0.3},
        {"biology_eps2": 0.12, "classifier_skill": 0.3},
        "predicted_class",
    )
    assert harms == ["separation by predicted_class within batch changed 0.200 -> 0.120 (-40%, more than 20%)"]


# ---------------------------------------------------------------------------- contracts and helpers


def test_recommendations_and_evaluations_round_trip_through_json():
    report = run_batch_qc(make_batches(shift=1.0, bridge=True, cells_per_unit=150), batch_column="batch")
    for recommendation in report.recommendations:
        assert Recommendation.from_dict(json.loads(json.dumps(recommendation.to_dict()))) == recommendation
    evaluation = _evaluation("robust_z", options={"covariates": ["predicted_class"]}, worsened_features=("x",))
    assert rec.CorrectionEvaluation.from_dict(json.loads(json.dumps(evaluation.to_dict()))) == evaluation


def test_batch_correct_command_quotes_values_with_spaces():
    command = rec.batch_correct_command(
        "ratio_control",
        batch_column="dataset_id",
        group="intensity:C0",
        projects=["F:/Project_3.13_single tp_3.15%_488", "F:/b"],
        chain="BROffsetCorrected_Crop",
        control=("Metadata_Treatment", "DMSO 0.1%"),
        covariates=["predicted_class", "Metadata_Dose"],
    )
    assert command == (
        'bfs batch_correct "F:/Project_3.13_single tp_3.15%_488;F:/b" --method ratio_control --group intensity:C0 '
        "--batch_column dataset_id --chain BROffsetCorrected_Crop --control_column Metadata_Treatment "
        '--control_label "DMSO 0.1%" --covariates "predicted_class,Metadata_Dose"'
    )


def test_batch_correct_command_replays_a_batch_map_families_and_predictions():
    command = rec.batch_correct_command(
        "robust_z",
        batch_column="batch_map",
        group="intensity:C0",
        projects=["F:/a", "F:/b"],
        batch_map="F:/maps/batches.csv",
        feature_families=["gpu", "cp"],
        predictions_name="run 2",
    )
    # The batch_map column exists only once the map is applied, and the request refuses both together.
    assert "--batch_column" not in command
    assert command == (
        'bfs batch_correct "F:/a;F:/b" --method robust_z --group intensity:C0 --batch_map F:/maps/batches.csv '
        '--feature_families "gpu,cp" --predictions_name "run 2"'
    )
    default = rec.batch_correct_command("robust_z", batch_column="dataset_id", group="g", feature_families=["all"])
    assert default.endswith("--group g --batch_column dataset_id")


def test_the_correction_command_reads_the_table_the_report_read():
    frame = make_batches(shift=1.0, bridge=True, cells_per_unit=150)
    report = run_batch_qc(
        frame,
        batch_column="batch",
        evaluate=False,
        batch_map="F:/maps/batches.csv",
        feature_families=("gpu",),
        predictions_name="run_a",
    )
    correction = _by_id(report, "correct:intensity:C0")
    assert "--batch_map F:/maps/batches.csv" in correction.cli and "--batch_column" not in correction.cli
    assert "--feature_families gpu --predictions_name run_a" in correction.cli
    plain = run_batch_qc(frame, batch_column="batch", evaluate=False)
    assert "--batch_column batch" in _by_id(plain, "correct:intensity:C0").cli


def test_the_correction_command_leaves_out_the_groups_unscored_columns():
    frame = make_batches(n_batches=5, units_per_batch=2, cells_per_unit=100, shift=1.0)
    # Absent from one batch's table: 80% present, so `bfs batch_correct --group` selects it, but it is never scored.
    frame["gpu_int_old_C0_nuclei"] = np.where(frame["batch"] == "B4", np.nan, frame[INTENSITY_C0[0]] + 3.0)
    report = run_batch_qc(frame, batch_column="batch", evaluate=False)
    assert report.dropped_features["gpu_int_old_C0_nuclei"] == "too few finite values: B4=0"
    correction = _by_id(report, "correct:intensity:C0")
    assert "gpu_int_old_C0_nuclei" not in correction.params["columns"]
    assert correction.cli.endswith("--exclude_columns gpu_int_old_C0_nuclei")
    assert "--exclude_columns" not in _by_id(report, "correct:intensity:C1").cli


def test_an_unattributable_shift_without_a_biology_column_is_not_called_confounded():
    frame = make_batches(shift=1.0, cells_per_unit=150).drop(columns="predicted_class")
    blocked = _by_id(run_batch_qc(frame, batch_column="batch"), "design:confounded")
    assert blocked.title == "Batch shift cannot be attributed to imaging: no automatic correction"
    confounded = run_batch_qc(
        make_batches(shift=1.0, confounded_classes=True, cells_per_unit=150), batch_column="batch"
    )
    assert _by_id(confounded, "design:confounded").title == "Batch is confounded with biology: no automatic correction"


def test_batch_qc_command_is_the_qc_report_command():
    assert rec.batch_qc_command(["F:/a b", "F:/c"], "BROffsetCorrected_Crop") == (
        'bfs qc_report "F:/a b" --project_roots "F:/a b;F:/c" --qc_chain BROffsetCorrected_Crop'
    )
    assert rec.batch_qc_command([], "<a chain every project has>") == (
        'bfs qc_report "<project root>" --project_roots "<project roots>" --qc_chain "<a chain every project has>"'
    )


@pytest.mark.parametrize(
    "group, label",
    [("intensity:C0", "channel C0 intensity"), ("intensity", "intensity"), ("density", "neighbour distance / density")],
)
def test_group_label_is_plain_language(group, label):
    assert rec.group_label(group) == label


def test_evaluation_skips_a_batch_the_report_left_out():
    # bfs qc_report evaluates on its whole table, small scene included; the report left S3 out.
    frame = make_batches(n_batches=1, units_per_batch=4, cells_per_unit=120)
    frame = pd.concat([frame[frame["scene_key"] != "S3"], frame[frame["scene_key"] == "S3"].head(12)])
    report = run_batch_qc(frame, batch_column="scene_key", unit_column=None, evaluate=False)
    assert report.params["batches_left_out"] == {"S3": 12}
    candidates = [rec.CorrectionCandidate("robust_z", "intensity:C0", INTENSITY_C0)]
    (evaluation,) = rec.evaluate_corrections(frame, report, candidates)
    assert evaluation.error is None and evaluation.rank == 1


def test_a_reprocess_command_carries_the_reports_qc_settings():
    report = _report(params={"batch_map": "batches.csv", "feature_families": ["gpu"], "seed": 3, "evaluate": False})
    metadata = {"Metadata_FeatureChain": {"a": "x", "b": "y", "c": "y"}}
    differs = next(r for r in rec.recommend(report, metadata) if r.id == "processing:differs")
    assert differs.cli == rec.batch_qc_command([], "<a chain every project has>", report)
    for flag in (
        "--qc_batch_columns auto --qc_batch_map batches.csv",
        "--qc_feature_families gpu",
        "--qc_seed 3",
        "--qc_biology_columns none",
        "--qc_candidate_corrections none",
        '--qc_eps2_thresholds "0.01,0.06,0.14"',
    ):
        assert flag in differs.cli
    assert "--qc_max_cells_per_batch" not in differs.cli  # this report did not record it


def test_a_reprocess_command_names_settings_equal_to_the_defaults():
    # A setting the command leaves out is read from the first project's CSV, which may hold another value.
    params = {
        "feature_families": ["all"],
        "unit_column": "scene_key",
        "bridge_columns": ["Metadata_Well"],
        "max_cells_per_batch": 3000,
        "seed": 0,
        "evaluate": True,
        "candidate_corrections": ["robust_z", "ratio_median", "quantile", "combat"],
    }
    command = rec.batch_qc_command(["P/a"], "BR_Crop", _report(params=params))
    for flag in (
        "--qc_feature_families all",
        "--qc_unit_column scene_key",
        "--qc_bridge_column Metadata_Well",
        "--qc_max_cells_per_batch 3000",
        "--qc_seed 0",
        '--qc_eps2_thresholds "0.01,0.06,0.14"',
        '--qc_unit_omega2_thresholds "0.1,0.25,0.5"',
        '--qc_classifier_skill_thresholds "0.1,0.3,0.6"',
        '--qc_candidate_corrections "robust_z,ratio_median,quantile,combat"',
    ):
        assert flag in command


def test_an_evaluated_report_without_a_list_repeats_every_correction_the_engine_tried():
    # The Data Viewer and the assistant run run_batch_qc(evaluate=True), which records no list; a command
    # without one reads qc_candidate_corrections from the CSV and drops control_robust_z, ratio_control, sphering.
    frame = make_batches(shift=1.0, cells_per_unit=150)
    frame["Metadata_Treatment"] = np.where(frame["scene_key"] == "S0", "DMSO", "drug")
    report = run_batch_qc(frame, batch_column="batch", control=("Metadata_Treatment", "DMSO"))
    assert "candidate_corrections" not in report.params
    tried = {e["method"] for e in _by_id(report, "correct:intensity:C0").evidence["evaluations"]}
    assert "control_robust_z" in tried
    command = rec.batch_qc_command(["P/a"], "BR_Crop", report)
    listed = shlex.split(command.split("--qc_candidate_corrections ")[1])[0].split(",")
    assert tried <= set(listed)
    assert listed == ["robust_z", "ratio_median", "quantile", "combat", "control_robust_z", "ratio_control", "sphering"]
    # Without a control, bfs qc_report refuses a control-based method, and the engine never tried one.
    plain = rec.batch_qc_command(["P/a"], "BR_Crop", _report(params={"evaluate": True}))
    assert '--qc_candidate_corrections "robust_z,ratio_median,quantile,combat"' in plain
    assert "--qc_candidate_corrections none" in rec.batch_qc_command(["P/a"], "x", _report(params={"evaluate": False}))
    assert "--qc_candidate_corrections" not in rec.batch_qc_command(["P/a"], "x", _report())  # nothing recorded


def test_the_listed_correction_methods_cover_every_candidate():
    design = DesignInfo(
        batch_column="batch",
        batches=("a", "b", "c"),
        confounding=(ConfoundingStat("predicted_class", 0.1, 2),),
        control_column="Metadata_Treatment",
        control_label="DMSO",
    )
    gain = [_group(sensitive=True, eps2=0.005, skill=0.5)]
    with_controls = rec.correction_candidates(_report(gain, design=design))
    without = rec.correction_candidates(_report(gain, design=replace(design, control_column=None, control_label=None)))
    assert {c.method for c in without} == set(rec._CANDIDATE_METHODS)
    assert {c.method for c in with_controls} | {c.method for c in without} == {
        *rec._CANDIDATE_METHODS,
        *rec._CONTROL_CANDIDATE_METHODS,
    }


def test_command_values_with_quotes_stay_one_shell_argument():
    command = rec.batch_correct_command(
        "ratio_control",
        batch_column="dataset_id",
        group="intensity:C0",
        projects=['F:/o"brien'],
        control=("Metadata_Donor", "O'Brien"),
        covariates=['say "hi"'],
        batch_map="F:/maps/it's.csv",
    )
    assert '--control_label "O\'Brien"' in command
    assert command.endswith("  " + rec._LEGACY_POWERSHELL_NOTE)  # Windows PowerShell 5.1 would strip the "
    assert shlex.split(command, comments=True) == [
        "bfs",
        "batch_correct",
        'F:/o"brien',
        "--method",
        "ratio_control",
        "--group",
        "intensity:C0",
        "--batch_map",
        "F:/maps/it's.csv",
        "--control_column",
        "Metadata_Donor",
        "--control_label",
        "O'Brien",
        "--covariates",
        'say "hi"',
    ]


_HOSTILE = (
    "O'Brien$(whoami)",  # bash and PowerShell both run $(...) inside double quotes
    "a`whoami`b",  # bash command substitution; PowerShell's escape character
    "$HOME $env:PATH",
    'say "hi"',
    "it’s ‘x’ „y”",  # PowerShell ends a string on the typographic quotes too
    "x;y & z | w",
    "@splat",
    "C:\\a b\\c",
    "1.50",
    "",
)


@pytest.mark.parametrize("value", _HOSTILE)
def test_shell_quote_posix_is_one_literal_argument(value):
    quoted = rec.shell_quote(value, "posix")
    assert shlex.split(quoted) == [value]
    # bash expands nothing inside single quotes; an unquoted value holds nothing it would expand.
    assert quoted.startswith("'") or not set("$`\"' ;&|\\") & set(quoted)


@pytest.mark.parametrize(
    ("value", "quoted"),
    [
        ("intensity:C0", "intensity:C0"),
        ("Metadata_Instrument+Metadata_AcquisitionDate", "Metadata_Instrument+Metadata_AcquisitionDate"),
        ("C:\\plates\\P1", "C:\\plates\\P1"),
        ("DMSO 0.1%", '"DMSO 0.1%"'),  # double quotes: literal in PowerShell, and cmd.exe reads them too
        ("gpu,cp", '"gpu,cp"'),  # a bare a,b is an array in PowerShell
        ("O'Brien", '"O\'Brien"'),
        ("", '""'),
        ("O'Brien$(whoami)", "'O''Brien$(whoami)'"),  # never "...$(...)": PowerShell would run it
        ("a`b", "'a`b'"),
        ('say "hi"', "'say \"hi\"'"),
        ("it’s $x", "'it’’s $x'"),
    ],
)
def test_shell_quote_powershell_picks_a_form_that_expands_nothing(value, quoted):
    assert rec.shell_quote(value, "powershell") == quoted


def test_shell_quote_defaults_to_the_shell_of_this_machine(monkeypatch):
    monkeypatch.setattr(rec, "COMMAND_SHELL", "posix")
    assert rec.shell_quote("O'Brien$(whoami)") == "'O'\"'\"'Brien$(whoami)'"
    assert rec.batch_correct_command("robust_z", batch_column="b", group="g", control=("c", "a b")).endswith(
        "--control_label 'a b'"
    )
    monkeypatch.setattr(rec, "COMMAND_SHELL", "powershell")
    assert rec.shell_quote("O'Brien$(whoami)") == "'O''Brien$(whoami)'"


def _control_commands(label: str) -> tuple[str, str]:
    """The bfs batch_correct and bfs qc_report commands naming ``label`` as the control."""
    report = _report(params={"control": ["Metadata_Dose", label], "evaluate": False})
    return (
        rec.batch_correct_command("robust_z", batch_column="b", group="g", control=("Metadata_Dose", label)),
        rec.batch_qc_command(["P/a"], "BR_Crop", report),
    )


@pytest.mark.parametrize("label", ['say "hi"', "", "a b\\", "tab\there\\"])
def test_powershell_commands_say_when_windows_powershell_5_would_change_a_value(label, monkeypatch):
    """Windows PowerShell 5.1 drops an empty argument, strips its double quotes, misreads a trailing backslash."""
    for command in _control_commands(label):
        # A PowerShell comment after the command: pasted whole, PowerShell 7.3 runs the command as printed.
        line, _, note = command.partition("  # ")
        assert note.startswith("needs PowerShell 7.3 or later") and f"_label {rec.shell_quote(label)}" in line
        # PowerShell 7.3+ passes arguments the 5.1 way too when the user picks the Legacy mode.
        assert "$PSNativeCommandArgumentPassing not 'Legacy'" in note
    monkeypatch.setattr(rec, "COMMAND_SHELL", "posix")  # a POSIX shell passes every value as written
    assert not any("PowerShell" in command for command in _control_commands(label))


@pytest.mark.parametrize("label", ["O'Brien$(whoami)", "it’s ‘x’ „y”", "“x y”", "C:\\a b\\c", "C:\\", "x;y & z | w"])
def test_powershell_commands_carry_no_note_for_a_value_windows_powershell_5_passes(label):
    assert not any("PowerShell" in command for command in _control_commands(label))


@pytest.mark.parametrize(
    ("label", "shell"),
    [
        ("DMSO", "PowerShell or cmd"),  # a bare word
        ("DMSO 0.1 uM", "PowerShell or cmd"),  # double quotes, which cmd.exe reads the same way
        ("O'Brien (x;y,z)", "PowerShell or cmd"),
        ("DMSO 0.1%", "PowerShell"),  # cmd.exe expands %VAR% even inside double quotes
        ("a!b c", "PowerShell"),  # and !VAR! under delayed expansion
        ("x & y", "PowerShell"),
        ("a^b c", "PowerShell"),
        ("a|b c", "PowerShell"),
        ("a<b>c d", "PowerShell"),
        ("O'Brien$(whoami)", "PowerShell"),  # single quotes, which cmd.exe passes on as characters
        ("a`b", "PowerShell"),
        ("a,b\\", "PowerShell"),  # "a,b\": the program reads \" as a quote character
        ('say "hi"', "PowerShell"),  # single quotes, and the PowerShell 7.3 note (a # cmd.exe passes on)
        ("", "PowerShell"),
    ],
)
def test_printed_commands_name_the_shell_that_reads_them(label, shell, monkeypatch):
    """The BFS2 Command Line shortcut opens cmd.exe, which reads PowerShell's single quotes as characters and
    runs & | < > ^: a command quoted for PowerShell says so, and 'PowerShell or cmd' only when both read it alike."""

    def commands() -> list[str]:
        correct = rec.batch_correct_command(
            "robust_z", projects=["P/a", "P/b"], batch_column="b", group="g", control=("Metadata_Dose", label)
        )
        return [correct, _control_commands(label)[1]]

    for command in commands():
        assert rec.command_shell_label(command) == shell, command
    # A placeholder for the projects is no command either shell can run as printed.
    assert rec.command_shell_label(_control_commands("DMSO")[0]) == "PowerShell"
    monkeypatch.setattr(rec, "COMMAND_SHELL", "posix")  # a POSIX shell: no Windows shell to tell apart
    assert [rec.command_shell_label(command) for command in commands()] == [None, None]


@pytest.mark.parametrize("value", ["1.50", "1_000", "None", "(x)", "1, 2", "0"])
def test_command_values_fire_would_parse_are_printed_as_typed(value):
    """bfs batch_correct and bfs qc_report take their text options as typed, so no Python-literal escaping."""
    command = rec.batch_correct_command("robust_z", batch_column="b", group="g", control=("Metadata_Dose", value))
    assert command.endswith(f"--control_label {rec.shell_quote(value)}")
    assert shlex.split(command)[-1] == value
