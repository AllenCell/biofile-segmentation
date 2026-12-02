"""Tests for bfs2.analytics.explore.groups: replicate-level group comparison."""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import pytest

pytest.importorskip("duckdb")
pd = pytest.importorskip("pandas")
stats = pytest.importorskip("scipy.stats")

from bfs2.analytics.explore import groups as G  # noqa: E402
from bfs2.analytics.explore.groups import GroupComparisonRequest, compare_groups  # noqa: E402
from bfs2.analytics.explore.structured_query import Condition  # noqa: E402
from bfs2.analytics.explore.views import ExploreError, open_view  # noqa: E402

pytestmark = pytest.mark.unit

FEATURE = "gpu_volume_um3_C0_nuclei"
CTRL = [100.0, 104.0, 98.0, 102.0]
DRUG = [150.0, 140.0, 160.0, 155.0]


def _treatment_plate(root: Path, *, aliased_date: bool = False, well: bool = False) -> Path:
    """8 scenes; scenes 0-3 ctrl, 4-7 drug; each scene's objects are v-1, v, v+1 (median v)."""
    rows = []
    for s, v in enumerate(CTRL + DRUG):
        treatment = "ctrl" if s < 4 else "drug"
        for o, delta in enumerate((-1.0, 0.0, 1.0), start=1):
            row = {
                "scene_id": f"plate_S{s}",
                "timepoint": 0,
                "object_id": o,
                FEATURE: v + delta,
                "Metadata_Treatment": treatment,
                "Metadata_Date": ("20250101" if s < 4 else "20250202") if aliased_date else "20250101",
            }
            if well:
                row["Metadata_Well"] = f"W{s // 2}"
            rows.append(row)
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "features" / "features.parquet")
    return root


def _class_plate(root: Path, n_scenes: int = 6) -> Path:
    """Classes a (objects 1-3) and b (objects 4-6) in every scene; b is larger by a scene-dependent amount."""
    rows, preds = [], []
    for s in range(n_scenes):
        for o in range(1, 7):
            cls = "a" if o <= 3 else "b"
            value = 100.0 + s + o + (20.0 + 3 * s if cls == "b" else 0.0)
            rows.append({"scene_id": f"p_S{s}", "timepoint": 0, "object_id": o, FEATURE: value})
            preds.append({"scene_id": f"p_S{s}", "timepoint": 0, "object_id": o, "predicted_class": cls})
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "features" / "features.parquet")
    run = root / "classifier_predictions" / "rf_1"
    run.mkdir(parents=True)
    pd.DataFrame(preds).to_csv(run / "predictions.csv", index=False)
    return root


def _single_scene(root: Path, *, tracked: bool, untracked: int = 0, scenes: int = 1) -> Path:
    """Objects 1-4 per timepoint (t 0 and 1) in each scene; object o is track o, except the last ``untracked``."""
    rows, luts = [], {}
    for s in range(scenes):
        scene = f"m_S{s}"
        for t in range(2):
            for o in range(1, 5):
                rows.append({"scene_id": scene, "timepoint": t, "object_id": o, FEATURE: 10.0 * o + t + 100.0 * s})
                if o <= 4 - untracked:
                    luts.setdefault(scene, []).append(
                        {"scene_id": scene, "timepoint": t, "object_id": o, "track_id": o, "parent_id": None}
                    )
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "features" / "features.parquet")
    if tracked:
        for scene, lut in luts.items():
            folder = root / "tracked" / "run" / scene
            folder.mkdir(parents=True)
            pd.DataFrame(lut).to_csv(folder / "object_id_to_track_id.csv", index=False)
    return root


@pytest.fixture
def plate(tmp_path):
    v = open_view(_treatment_plate(tmp_path / "plate"))
    yield v
    v.close()


def test_independent_contrast_matches_hand_computation(plate):
    res = compare_groups(plate, GroupComparisonRequest(FEATURE, "Metadata_Treatment", reference="ctrl"))
    assert res.replicate_unit == "scene_key"
    (c,) = res.contrasts
    assert c.design == "independent" and (c.n, c.n_reference) == (4, 4)
    m1, m2 = statistics.fmean(DRUG), statistics.fmean(CTRL)
    assert c.difference == pytest.approx(m1 - m2)
    assert c.ratio == pytest.approx(m1 / m2)
    pooled = math.sqrt((3 * statistics.variance(DRUG) + 3 * statistics.variance(CTRL)) / 6)
    assert c.effect_size == pytest.approx((1 - 3 / (4 * 8 - 9)) * (m1 - m2) / pooled)
    se = math.sqrt(statistics.variance(DRUG) / 4 + statistics.variance(CTRL) / 4)
    welch = stats.ttest_ind(DRUG, CTRL, equal_var=False)
    half = stats.t.ppf(0.975, welch.df) * se
    assert c.difference_ci == pytest.approx((m1 - m2 - half, m1 - m2 + half))
    assert c.p_value == pytest.approx(stats.mannwhitneyu(DRUG, CTRL, alternative="two-sided").pvalue)
    assert c.p_adjusted == pytest.approx(c.p_value)
    summary = {g.group: g for g in res.groups}
    assert summary["ctrl"].median == pytest.approx(statistics.median(CTRL)) and summary["ctrl"].n_objects == 12
    assert not any("coincide" in w for w in res.warnings)
    assert res.feature == FEATURE and res.objects_used == 24


def test_batch_aliased_with_groups_is_warned(tmp_path):
    v = open_view(_treatment_plate(tmp_path / "p", aliased_date=True))
    try:
        res = compare_groups(v, GroupComparisonRequest(FEATURE, "Metadata_Treatment"))
        assert any("Metadata_Date" in w and "coincide" in w for w in res.warnings)
    finally:
        v.close()


def test_paired_design_uses_wilcoxon_on_replicate_medians(tmp_path):
    v = open_view(_class_plate(tmp_path / "p"))
    try:
        res = compare_groups(v, GroupComparisonRequest(FEATURE, "predicted_class", reference="a"))
        (c,) = res.contrasts
        assert c.design == "paired" and c.n == 6
        a = [100.0 + s + 2 for s in range(6)]
        b = [100.0 + s + 5 + 20.0 + 3 * s for s in range(6)]
        assert c.difference == pytest.approx(statistics.fmean([y - x for x, y in zip(a, b, strict=True)]))
        assert c.p_value == pytest.approx(stats.wilcoxon(b, a).pvalue)
        assert c.effect_size_kind == "g_z (paired)"
        assert any("circularity" in w for w in res.warnings)
    finally:
        v.close()


def test_fewer_than_three_replicates_gets_no_inference(tmp_path):
    v = open_view(_class_plate(tmp_path / "p", n_scenes=2))
    try:
        res = compare_groups(v, GroupComparisonRequest(FEATURE, "predicted_class"))
        (c,) = res.contrasts
        assert c.p_value is None and c.difference_ci is None and c.effect_size is None
        assert "Fewer than 3" in (c.note or "")
        assert any("Fewer than 3" in w for w in res.warnings)
        assert c.to_dict()["p_value"] is None
    finally:
        v.close()


def test_object_level_replicates_are_refused(plate):
    with pytest.raises(ExploreError, match="objects as replicates"):
        compare_groups(plate, GroupComparisonRequest(FEATURE, "Metadata_Treatment", replicate="object"))


def test_group_and_reference_validation(plate):
    with pytest.raises(ExploreError, match="No objects in group"):
        compare_groups(plate, GroupComparisonRequest(FEATURE, "Metadata_Treatment", groups=("ctrl", "nope")))
    with pytest.raises(ExploreError, match="reference"):
        compare_groups(plate, GroupComparisonRequest(FEATURE, "Metadata_Treatment", reference="nope"))
    with pytest.raises(ExploreError, match="at least two groups"):
        compare_groups(plate, GroupComparisonRequest(FEATURE, "Metadata_Treatment", groups=("ctrl",)))
    with pytest.raises(ExploreError, match="text"):
        compare_groups(plate, GroupComparisonRequest("scene_id", "Metadata_Treatment"))
    with pytest.raises(ExploreError, match="confidence"):
        compare_groups(plate, GroupComparisonRequest(FEATURE, "Metadata_Treatment", confidence=1.5))
    with pytest.raises(ExploreError, match="at least one"):
        compare_groups([], GroupComparisonRequest(FEATURE, "Metadata_Treatment"))


def test_where_and_explicit_replicate_column(plate):
    res = compare_groups(
        plate,
        GroupComparisonRequest(
            FEATURE, "Metadata_Treatment", replicate="scene_key", where=(Condition("object_id", "==", 2),)
        ),
    )
    assert res.objects_used == 8
    assert "where object_id == 2" in res.description


def test_auto_replicate_prefers_wells(tmp_path):
    v = open_view(_treatment_plate(tmp_path / "p", well=True))
    try:
        res = compare_groups(v, GroupComparisonRequest(FEATURE, "Metadata_Treatment"))
        assert res.replicate_unit == "Metadata_Well"
        assert {g.n_replicates for g in res.groups} == {2}
    finally:
        v.close()


def test_well_replicates_are_kept_apart_per_plate(tmp_path):
    """Test that the same well name on two plates is two replicates, not one.

    Regression: the replicate was the well name alone, so ctrl's A01 on plates P1 and P2 was
    one replicate whose median pooled both wells, and each group had 1 replicate instead of 2.
    """
    root = _treatment_plate(tmp_path / "p")
    frame = pd.read_parquet(root / "features" / "features.parquet")
    scene = frame["scene_id"].str.extract(r"S(\d+)$")[0].astype(int)
    frame["Metadata_Plate"] = ["P1" if s % 4 < 2 else "P2" for s in scene]  # two sites per well
    frame["Metadata_Well"] = ["A01" if s < 4 else "A02" for s in scene]
    frame.to_parquet(root / "features" / "features.parquet")
    v = open_view(root)
    try:
        res = compare_groups(v, GroupComparisonRequest(FEATURE, "Metadata_Treatment", reference="ctrl"))
        assert res.replicate_unit == "Metadata_Well"
        summary = {g.group: g for g in res.groups}
        assert summary["ctrl"].n_replicates == 2 and summary["drug"].n_replicates == 2
        # ctrl P1:A01 pools scenes 0-1 (100, 104), P2:A01 scenes 2-3 (98, 102); each object is v-1, v, v+1.
        assert summary["ctrl"].median == pytest.approx(statistics.median([102.0, 100.0]))
    finally:
        v.close()


def test_track_replicates_are_kept_apart_per_scene(tmp_path):
    """Test that track 1 of two scenes is two replicates, not one.

    Regression: an explicit replicate="track_id" keyed a replicate on the track id alone, and
    track ids restart in every scene, so scene 0's and scene 1's track 1 pooled into one median.
    """
    v = open_view(_single_scene(tmp_path / "m", tracked=True, scenes=2))
    try:
        res = compare_groups(v, GroupComparisonRequest(FEATURE, "timepoint", replicate="track_id", reference="0"))
        assert res.replicate_unit == "track_id"
        assert {g.n_replicates for g in res.groups} == {8}
        (c,) = res.contrasts
        assert c.design == "paired" and c.n == 8
        assert c.difference == pytest.approx(1.0)  # every track grows by exactly 1 from t0 to t1
    finally:
        v.close()


def test_objects_without_a_replicate_value_are_left_out_and_counted(tmp_path):
    """Test that a NULL well is not a replicate: its objects are excluded and the warning counts them.

    Regression: NULL wells became one "<none>" replicate per group, so two wells plus the
    unannotated rows read as 3 replicates (enough for inference), paired across groups by that key.
    """
    root = _treatment_plate(tmp_path / "p", well=True)
    frame = pd.read_parquet(root / "features" / "features.parquet")
    frame.loc[frame["scene_id"].isin(["plate_S3", "plate_S7"]), "Metadata_Well"] = None
    frame.to_parquet(root / "features" / "features.parquet")
    v = open_view(root)
    try:
        res = compare_groups(v, GroupComparisonRequest(FEATURE, "Metadata_Treatment", reference="ctrl"))
        assert res.replicate_unit == "Metadata_Well"
        assert {g.n_replicates for g in res.groups} == {2}
        assert res.objects_used == 18 and res.objects_excluded_missing == 0
        assert "6 objects with no Metadata_Well value were left out: they belong to no replicate." in res.warnings
        (c,) = res.contrasts
        assert c.design == "independent" and (c.n, c.n_reference) == (2, 2) and c.p_value is None
    finally:
        v.close()


def test_untracked_objects_are_not_a_track_replicate(tmp_path):
    v = open_view(_single_scene(tmp_path / "m", tracked=True, untracked=1))
    try:
        res = compare_groups(v, GroupComparisonRequest(FEATURE, "timepoint"))
        assert res.replicate_unit == "track_id"
        assert {g.n_replicates for g in res.groups} == {3}
        assert any(w.startswith("2 objects with no track_id value") for w in res.warnings)
    finally:
        v.close()


def test_a_blank_well_column_falls_back_to_scenes(tmp_path):
    root = _treatment_plate(tmp_path / "p", well=True)
    frame = pd.read_parquet(root / "features" / "features.parquet")
    frame["Metadata_Well"] = pd.Series([None] * len(frame), dtype="string")
    frame.to_parquet(root / "features" / "features.parquet")
    v = open_view(root)
    try:
        res = compare_groups(v, GroupComparisonRequest(FEATURE, "Metadata_Treatment"))
        assert res.replicate_unit == "scene_key"
        assert {g.n_replicates for g in res.groups} == {4}
    finally:
        v.close()


def test_contrast_pairs_only_when_most_replicates_are_shared():
    """Test that one shared well does not turn a 10-vs-11 comparison into a paired test of n=1."""
    a = {f"w{i}": (100.0 + i, 5) for i in range(1, 11)}
    b = {f"w{i}": (150.0 + i, 5) for i in range(10, 21)}
    c = G._contrast("b", "a", b, a, 0.95)
    assert c.design == "independent" and (c.n, c.n_reference) == (11, 10)
    assert c.p_value is not None
    assert "1 replicate(s) are in both groups" in (c.note or "")

    mostly = G._contrast("b", "a", {f"w{i}": (150.0 + i, 5) for i in range(1, 8)}, a, 0.95)
    assert mostly.design == "paired" and mostly.n == 7
    assert "3 replicate(s) present in only one" in (mostly.note or "")
    too_few = G._contrast("b", "a", {"w1": (1.0, 5), "w2": (2.0, 5)}, {"w1": (0.0, 5), "w2": (1.0, 5)}, 0.95)
    assert too_few.design == "independent" and too_few.p_value is None


def test_independent_contrast_notes_the_shared_replicates_it_includes():
    """Regression (CodeRabbit #912, W5-06): when two groups shared replicates but too few to pair, the
    independent test used them on both sides with no note, while the paired test reports what it leaves out."""
    a = {f"w{i}": (100.0 + i, 5) for i in range(1, 11)}
    shared_two = G._contrast(
        "b", "a", {**{f"x{i}": (150.0 + i, 5) for i in range(8)}, "w1": (9.0, 5), "w2": (8.0, 5)}, a, 0.95
    )
    assert shared_two.design == "independent" and shared_two.p_value is not None
    assert shared_two.note is not None and shared_two.note.startswith("2 replicate(s) are in both groups")
    apart = G._contrast("b", "a", {f"x{i}": (150.0 + i, 5) for i in range(10)}, a, 0.95)
    assert apart.design == "independent" and apart.note is None
    too_few = G._contrast("b", "a", {"w1": (1.0, 5), "w2": (2.0, 5)}, {"w1": (0.0, 5), "w2": (1.0, 5)}, 0.95)
    assert too_few.note == (
        "Fewer than 3 replicates; no interval or p-value. 2 replicate(s) are in both groups, too few to pair; "
        "the independent comparison counts them on both sides as if they were independent."
    )


def test_single_scene_falls_back_to_tracks_with_a_warning(tmp_path):
    v = open_view(_single_scene(tmp_path / "m", tracked=True))
    try:
        res = compare_groups(v, GroupComparisonRequest(FEATURE, "timepoint"))
        assert res.replicate_unit == "track_id"
        assert any("tracks within it" in w for w in res.warnings)
        assert res.contrasts[0].design == "paired"
    finally:
        v.close()


def test_single_untracked_scene_cannot_be_compared(tmp_path):
    v = open_view(_single_scene(tmp_path / "m", tracked=False))
    try:
        with pytest.raises(ExploreError, match="Nothing to replicate on"):
            compare_groups(v, GroupComparisonRequest(FEATURE, "timepoint"))
    finally:
        v.close()


def test_projects_as_groups_are_independent_and_flagged(tmp_path):
    a = open_view(_treatment_plate(tmp_path / "a"))
    b = open_view(_treatment_plate(tmp_path / "b"))
    try:
        res = compare_groups([a, b], GroupComparisonRequest(FEATURE, "project"))
        assert res.contrasts[0].design == "independent"
        assert res.contrasts[0].difference == pytest.approx(0.0)
        assert any("coincide with project" in w for w in res.warnings)
        assert res.replicate_unit == "scene_key within project"
    finally:
        a.close()
        b.close()


def test_benjamini_hochberg_matches_reference_values():
    # R: p.adjust(c(0.01, 0.04, 0.03, 0.005), "BH") -> 0.02 0.04 0.04 0.02
    assert G.benjamini_hochberg([0.01, 0.04, None, 0.03, 0.005]) == pytest.approx([0.02, 0.04, None, 0.04, 0.02])
    assert G.benjamini_hochberg([]) == []
    assert G.benjamini_hochberg([0.9, 0.95]) == pytest.approx([0.95, 0.95])


def test_benjamini_hochberg_matches_statsmodels_when_installed():
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    assert G.benjamini_hochberg(p) == pytest.approx(list(multitest.multipletests(p, method="fdr_bh")[1]))


def test_paired_and_independent_helpers_degenerate_cases():
    same = G._paired([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 0.95)
    assert same["p"] == 1.0 and same["ci"] is None and same["g"] is None
    flat = G._independent([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], 0.95)
    assert flat["ci"] is None and flat["g"] is None
    assert G._t_ci(0.0, float("nan"), 3, 0.95) is None


def test_aliased_requires_one_value_per_group_and_a_difference():
    batches = {
        "date": {"a": {"1"}, "b": {"2"}},
        "inst": {"a": {"x"}, "b": {"x"}},
        "mixed": {"a": {"1", "2"}, "b": {"3"}},
    }
    assert G._aliased(batches, ["a", "b"]) == ["date"]


def test_to_dict_is_compact(plate):
    d = compare_groups(plate, GroupComparisonRequest(FEATURE, "Metadata_Treatment")).to_dict()
    assert d["reference"] == "ctrl" or d["reference"] == "drug"
    assert set(d["contrasts"][0]) >= {"difference", "difference_ci", "ratio", "effect_size", "p_value", "p_adjusted"}
    assert d["groups"][0]["n_replicates"] == 4
