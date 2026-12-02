"""Tests for bfs2.analytics.explore.structured_query: validated, bound, read-only queries."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

import pytest

pytest.importorskip("duckdb")
pd = pytest.importorskip("pandas")

from bfs2.analytics.explore import structured_query as SQ  # noqa: E402
from bfs2.analytics.explore.structured_query import (  # noqa: E402
    Bin,
    Condition,
    Measure,
    StructuredQuery,
    run_query,
)
from bfs2.analytics.explore.views import ColumnResolutionError, ExploreError, QueryTimeout, open_view  # noqa: E402

pytestmark = pytest.mark.unit

CHAIN = "_Denoised_Crop"
VOL = f"gpu_volume_um3_C0_nuclei{CHAIN}"
INT = f"gpu_int_mean_C0_nuclei{CHAIN}"


def _frame() -> pd.DataFrame:
    rows = []
    for s in range(5):
        for o in range(1, 11 + s):
            rows.append(
                {
                    "scene_id": f"p_S{s}",
                    "timepoint": 0,
                    "object_id": o,
                    VOL: None if (s == 0 and o == 1) else float(100 * s + o * 3 + (o % 4)),
                    INT: float(o * 10 + s),
                    f"gpu_volume_um3_C1_nuclei{CHAIN}": float(o),
                    "label": "x" if o % 3 else "y",
                }
            )
    return pd.DataFrame(rows)


def _project(root: Path, *, vol_offset: float = 0.0) -> Path:
    """A project of :func:`_frame`; ``vol_offset`` is added to every C0 volume."""
    frame = _frame()
    frame[VOL] += vol_offset
    (root / "features").mkdir(parents=True)
    frame.drop(columns=["label"]).to_parquet(root / "features" / "features.parquet")
    run = root / "classifier_predictions" / "rf_1"
    run.mkdir(parents=True)
    preds = frame[["scene_id", "timepoint", "object_id", "label"]].rename(columns={"label": "predicted_class"})
    preds = preds[preds["object_id"] != 2]  # object 2 of every scene unlabelled
    preds.to_csv(run / "predictions.csv", index=False)
    return root


@pytest.fixture
def view(tmp_path):
    v = open_view(_project(tmp_path / "p"))
    yield v
    v.close()


def _q(**kwargs) -> StructuredQuery:
    return StructuredQuery(**kwargs)


def test_injection_attempt_is_bound_and_matches_nothing(view):
    res = run_query(view, _q(where=(Condition("predicted_class", "==", "x' OR 1=1 --"),)))
    assert res.rows == ((0, 0),)
    assert res.columns == ("count(*)", "n_objects")


def test_unknown_and_ambiguous_columns_are_refused(view):
    with pytest.raises(ColumnResolutionError, match="Did you mean") as err:
        run_query(view, _q(measures=(Measure("gpu_volum_um3_C0_nuclei"),)))
    assert "gpu_volume_um3_C0_nuclei" in err.value.suggestions
    with pytest.raises(ColumnResolutionError, match="ambiguous") as amb:
        run_query(view, _q(measures=(Measure("gpu_volume_um3"),)))
    assert len(amb.value.candidates) == 2


def test_object_median_by_class_handles_null_group_and_excludes_missing(view):
    res = run_query(view, _q(measures=(Measure("gpu_volume_um3_C0_nuclei"),), group_by=("predicted_class",)))
    frame = _frame()
    frame.loc[frame["object_id"] == 2, "label"] = None
    used = frame[frame[VOL].notna()]
    expected = used.groupby("label", dropna=False)[VOL].median()
    got = {r[0]: r[1] for r in res.rows}
    assert got["x"] == pytest.approx(expected["x"]) and got["y"] == pytest.approx(expected["y"])
    assert got[None] == pytest.approx(used[used["label"].isna()][VOL].median())
    assert res.objects_excluded_missing == 1 and res.objects_used == len(used)
    assert res.columns == ("predicted_class", "median(gpu_volume_um3_C0_nuclei)", "n_objects")
    assert res.to_dict()["rows"][-1][0] == "<none>"


def test_replicate_mode_equals_groupby_median_then_aggregate(view):
    res = run_query(
        view,
        _q(measures=(Measure("gpu_volume_um3_C0_nuclei", "mean"),), group_by=("predicted_class",), per="replicate"),
    )
    frame = _frame()
    frame["scene_key"] = frame["scene_id"].str.extract(r"(S\d+)")[0]
    frame.loc[frame["object_id"] == 2, "label"] = None
    frame = frame[frame[VOL].notna() & frame["label"].notna()]
    per_rep = frame.groupby(["label", "scene_key"])[VOL].median().groupby("label").agg(["mean", "count"])
    got = {r[0]: r for r in res.rows}
    for label in ("x", "y"):
        assert got[label][1] == pytest.approx(per_rep.loc[label, "mean"])
        assert got[label][2] == per_rep.loc[label, "count"]  # n_replicates
    assert res.columns[-2:] == ("n_replicates", "n_objects")


def test_limit_truncated_order_and_natural_scene_order(view):
    res = run_query(view, _q(measures=(Measure("*", "count"),), group_by=("scene_key",), limit=3))
    assert [r[0] for r in res.rows] == ["S0", "S1", "S2"]
    assert res.groups_total == 5 and res.truncated
    top = run_query(view, _q(measures=(Measure("*", "count"),), group_by=("scene_key",), order_by="count", limit=1))
    assert top.rows[0][0] == "S4"
    with pytest.raises(ExploreError, match="order_by"):
        run_query(view, _q(measures=(Measure("*", "count"),), order_by="nope"))


def test_bins_quantile_and_width(view):
    res = run_query(view, _q(measures=(Measure("*", "count"),), bins=(Bin("gpu_volume_um3_C1_nuclei", 2, "width"),)))
    labels = [r[0] for r in res.rows]
    assert labels == ["[1.0, 7.5)", "[7.5, 14.0]"]
    assert sum(r[1] for r in res.rows) == len(_frame())
    q = run_query(view, _q(measures=(Measure("*", "count"),), bins=(Bin("gpu_volume_um3_C1_nuclei", 4),)))
    assert len(q.rows) == 4 and q.rows[0][0].startswith("[1.0,")
    with pytest.raises(ExploreError, match="numeric"):
        run_query(view, _q(measures=(Measure("*", "count"),), bins=(Bin("predicted_class", 2),)))


def test_constant_bin_column_yields_one_bin(view):
    key = SQ._bin_key(view, Bin("timepoint", 3), "TRUE", [], "")
    assert key.params == ("[0.0]",)
    res = run_query(view, _q(measures=(Measure("*", "count"),), bins=(Bin("timepoint", 3),)))
    assert res.rows == (("[0.0]", 60, 60),)


def test_constant_bin_leaves_missing_values_in_the_none_group(view):
    """Test that objects with no value in a one-value bin column are not given that value.

    Regression: the one-bin label was a constant, so the object with no C0 volume landed in
    the bin of the measured value instead of the missing group a multi-bin query gives it.
    """
    s0_obj2 = (Condition("scene_key", "==", "S0"), Condition("object_id", "<=", 2))
    res = run_query(view, _q(where=s0_obj2, bins=(Bin("gpu_volume_um3_C0_nuclei", 3),)))
    assert {r[0]: r[1] for r in res.rows} == {"[8.0]": 1, None: 1}


def test_count_of_a_column_uses_the_complete_cases_of_the_other_measures(view):
    """Test that count(column) counts the same objects as the value measures beside it.

    Regression: count(*) and the value aggregates used complete cases while count(column)
    counted every object with a value, so count(int) read 60 next to a mean over 59 objects.
    """
    res = run_query(view, _q(measures=(Measure("gpu_volume_um3_C0_nuclei", "mean"), Measure(INT, "count"))))
    assert res.columns[1:] == (f"count({INT[: -len(CHAIN)]})", "n_objects")
    assert res.rows[0][1:] == (59, 59)
    alone = run_query(view, _q(measures=(Measure(INT, "count"), Measure("gpu_volume_um3_C0_nuclei", "n_missing"))))
    assert alone.rows[0][:2] == (60, 1)  # no value measure: every object with a value, and n_missing apart


def test_rows_mode_sample_is_seeded_and_counts_matches(view):
    q = _q(rows=("scene_key", "object_id", "gpu_volume_um3_C0_nuclei"), sample=4, seed=7)
    a, b = run_query(view, q), run_query(view, q)
    assert a.rows == b.rows and len(a.rows) == 4
    assert a.objects_used == 4 and "of 60 matching" in a.notes[0]
    ordered = run_query(view, _q(rows=("object_id",), order_by="object_id", limit=1))
    assert ordered.rows == ((14,),)
    assert ordered.groups_total == 60 and ordered.truncated


def test_count_n_missing_and_default_count(view):
    res = run_query(
        view, _q(measures=(Measure("gpu_volume_um3_C0_nuclei", "n_missing"), Measure("object_id", "count")))
    )
    assert res.rows[0][:2] == (1, 60)
    assert run_query(view, _q()).rows[0][0] == 60


@pytest.mark.parametrize(
    ("cond", "expected"),
    [
        (Condition("scene_key", "in", ["S0", "S1"]), 10 + 11),
        (Condition("scene_key", "not_in", ["S0"]), 50),
        (Condition("object_id", "between", [2, 3]), 10),
        (Condition("object_id", ">=", 13), 2 + 1),
        (Condition("object_id", "!=", 1), 55),
        (Condition("gpu_volume_um3_C0_nuclei", "is_null"), 1),
        (Condition("gpu_volume_um3_C0_nuclei", "not_null"), 59),
        (Condition("object_id", "<", "3"), 10),
    ],
)
def test_where_operators(view, cond, expected):
    assert run_query(view, _q(where=(cond,))).rows[0][0] == expected


@pytest.mark.parametrize(
    ("cond", "message"),
    [
        (Condition("object_id", ">", "abc"), "not a number"),
        (Condition("object_id", "between", [5, 1]), "low is above high"),
        (Condition("object_id", "between", [1]), r"\[low, high\]"),
        (Condition("scene_key", "between", ["a", "b"]), "numeric"),
        (Condition("scene_key", "in", []), "non-empty list"),
        (Condition("scene_key", "in", list(range(501))), "at most 500"),
        (Condition("scene_key", "is_null", 1), "takes no value"),
        (Condition("scene_key", "<", "S1"), "numeric column"),
        (Condition("scene_key", "==", None), "needs a value"),
        (Condition("scene_key", "==", ["S1"]), "one value"),
        (Condition("object_id", "==", float("inf")), "finite"),
        (Condition("object_id", "==", True), "not a number"),
        (Condition("scene_key", "like", "S%"), "Unknown operator"),  # type: ignore[arg-type]
    ],
)
def test_where_refusals(view, cond, message):
    with pytest.raises(ExploreError, match=message):
        SQ.build_where(view, [cond])


@pytest.mark.parametrize(
    ("query", "message"),
    [
        (StructuredQuery(measures=(Measure("object_id"),), rows=("object_id",)), "not both"),
        (StructuredQuery(measures=tuple(Measure("object_id") for _ in range(21))), "At most 20"),
        (StructuredQuery(rows=tuple("object_id" for _ in range(31))), "At most 30"),
        (StructuredQuery(limit=0), "limit"),
        (StructuredQuery(limit=201), "limit"),
        (StructuredQuery(per="well"), "per must be"),  # type: ignore[arg-type]
        (StructuredQuery(measures=(Measure("object_id", "mode"),)), "Unknown aggregate"),  # type: ignore[arg-type]
        (StructuredQuery(measures=(Measure("*", "mean"),)), "only valid with agg 'count'"),
        (StructuredQuery(bins=(Bin("object_id", 1),)), "between 2 and 50"),
        (StructuredQuery(bins=(Bin("object_id", 3, "log"),)), "bin mode"),  # type: ignore[arg-type]
        (StructuredQuery(rows=("object_id",), group_by=("scene_key",)), "need measures"),
        (StructuredQuery(rows=("object_id",), sample=0), "sample must be"),
        (StructuredQuery(sample=5), "sample applies to rows"),
        (StructuredQuery(group_by=("a", "b", "c", "d", "e", "f")), "At most 5"),
        (StructuredQuery(measures=(Measure("predicted_class", "mean"),)), "numeric"),
    ],
)
def test_query_refusals(view, query, message):
    with pytest.raises(ExploreError, match=message):
        run_query(view, query)


def test_too_many_groups_is_refused(view, monkeypatch):
    monkeypatch.setattr(SQ, "MAX_GROUPS", 3)
    with pytest.raises(ExploreError, match="at most 3"):
        run_query(view, _q(group_by=("scene_key",)))


def test_csv_holds_every_row_and_never_overwrites(view, tmp_path):
    out = tmp_path / "q" / "scenes.csv"
    res = run_query(view, _q(measures=(Measure("*", "count"),), group_by=("scene_key",), limit=2), csv_path=out)
    assert res.csv == out.as_posix() and len(res.rows) == 2
    with out.open(encoding="utf-8") as fh:
        assert len(list(csv.reader(fh))) == 1 + 5
    with pytest.raises(FileExistsError):
        run_query(view, _q(), csv_path=out)


def test_multi_project_prepends_project_column(view, tmp_path):
    other = open_view(_project(tmp_path / "q"))
    try:
        res = run_query([view, other], _q(group_by=("predicted_class",)))
        assert res.columns[0] == "project"
        assert {r[0] for r in res.rows} == {"p", "q"}
        rows = run_query([view, other], _q(rows=("object_id",), limit=3))
        assert rows.columns == ("project", "object_id")
        grouped = run_query([view, other], _q(group_by=("project",)))
        assert {r[1] for r in grouped.rows} == {"p", "q"}
    finally:
        other.close()


def test_multi_project_rows_order_by_merges_the_projects(view, tmp_path):
    """Test that a row listing ordered across projects holds the extremes of every project, in order.

    Regression: each project was ordered and cut on its own and the lists were joined in project
    order, so the 5 "largest" objects of two projects were project p's 5 largest while every object
    of project q was larger, and the CSV was grouped by project instead of ordered.
    """
    other = open_view(_project(tmp_path / "q", vol_offset=1000.0))
    try:
        both = pd.concat([_frame()[VOL], _frame()[VOL] + 1000.0]).dropna()
        top = run_query(
            [view, other],
            _q(rows=("scene_key", "gpu_volume_um3_C0_nuclei"), order_by="gpu_volume_um3_C0_nuclei", limit=5),
        )
        assert top.columns == ("project", "scene_key", "gpu_volume_um3_C0_nuclei")
        assert [r[0] for r in top.rows] == ["q"] * 5
        assert [r[2] for r in top.rows] == sorted(both, reverse=True)[:5]

        out = tmp_path / "rows.csv"
        low = run_query(
            [view, other],
            _q(rows=("object_id",), order_by="gpu_volume_um3_C0_nuclei", descending=False, limit=3),
            csv_path=out,
        )
        assert low.columns == ("project", "object_id")  # the sort column was not requested
        assert low.rows[0] == ("p", 2)  # object 1 of scene 0 has no volume
        with out.open(encoding="utf-8") as fh:
            written = list(csv.reader(fh))
        assert written[0] == ["project", "object_id"]
        assert [r[0] for r in written[1:]] == ["p"] * 59 + ["q"] * 59 + ["p", "q"]  # missing volumes last
        assert written[-2:] == [["p", "1"], ["q", "1"]]
    finally:
        other.close()


def test_multi_project_order_by_a_column_text_in_one_project_and_numeric_in_another(view, tmp_path):
    """Test that the merge orders numbers, then text, then missing values instead of raising TypeError."""
    root = tmp_path / "q"
    (root / "features").mkdir(parents=True)
    frame = _frame().drop(columns=["label"])
    frame[VOL] = [None if v != v else f"v{int(v):04d}" for v in frame[VOL]]  # stored as text in project q
    frame.to_parquet(root / "features" / "features.parquet")
    other = open_view(root)
    try:
        for descending in (True, False):
            res = run_query(
                [view, other],
                _q(rows=("gpu_volume_um3_C0_nuclei",), order_by="gpu_volume_um3_C0_nuclei", descending=descending),
                csv_path=tmp_path / f"rows_{descending}.csv",
            )
            with (tmp_path / f"rows_{descending}.csv").open(encoding="utf-8") as fh:
                written = [tuple(r) for r in list(csv.reader(fh))[1:]]
            projects = [p for p, _ in written]
            assert projects == ["p"] * 59 + ["q"] * 59 + ["p", "q"]  # numbers, then text, then missing
            numbers = [float(v) for p, v in written[:59]]
            texts = [v for p, v in written[59:118]]
            assert numbers == sorted(numbers, reverse=descending)
            assert texts == sorted(texts, reverse=descending)
            assert written[-2:] == [("p", ""), ("q", "")]
            assert res.rows[0][0] == "p"
    finally:
        other.close()


def test_merge_order_sorts_numbers_before_text_and_missing_last():
    rows = [("a", "x"), ("b", 2), ("c", None), ("d", 1.5), ("e", "a")]
    assert [r[0] for r in SQ._merge_order(rows, 1, descending=False)] == ["d", "b", "e", "a", "c"]
    assert [r[0] for r in SQ._merge_order(rows, 1, descending=True)] == ["b", "d", "a", "e", "c"]


def test_timeouts_propagate(view, monkeypatch):
    def slow(*_args, **_kwargs):
        raise QueryTimeout("stopped")

    monkeypatch.setattr(view, "execute", slow)
    with pytest.raises(QueryTimeout):
        run_query(view, _q())


def test_helpers():
    assert sorted(["S10", "S2", None, "S1"], key=SQ.natural_key) == ["S1", "S2", "S10", None]
    assert SQ.natural_key(3) < SQ.natural_key("a")
    with pytest.raises(ExploreError):
        SQ._assert_select("DROP TABLE merged")
    with pytest.raises(ExploreError):
        SQ._assert_select("SELECT 1; SELECT 2")
    conds = SQ.conditions_from_dicts([{"column": "a", "op": "in", "value": [1]}])
    assert conds == (Condition("a", "in", [1]),)
    with pytest.raises(ExploreError, match="Unknown operator"):
        SQ.conditions_from_dicts([{"column": "a", "op": "~"}])


def test_replicate_column_prefers_wells(view):
    assert SQ.replicate_column(view) == "scene_key"


def test_replicate_mode_keeps_same_named_wells_on_two_plates_apart(tmp_path):
    """Test that per="replicate" takes one replicate per (plate, well), not per well name.

    Regression: the replicate key was the well alone, so well A01 of plates P1 and P2 was
    one replicate, its median taken over both wells' objects.
    """
    from bfs2.analytics.plate_map import plate_map_path, write_plate_map

    root = _project(tmp_path / "p")
    plates, wells = ["P1", "P2", "P1", "P2", "P1"], ["A01", "A01", "A02", "A02", "A03"]
    plate_map = {"scene_id": [f"p_S{s}" for s in range(5)], "Metadata_Plate": plates, "Metadata_Well": wells}
    write_plate_map(plate_map_path(root), pd.DataFrame(plate_map))
    v = open_view(root)
    try:
        c1 = "gpu_volume_um3_C1_nuclei"
        res = run_query(v, _q(measures=(Measure(c1, "median"),), per="replicate"))
        assert res.columns == (f"median({c1} per Metadata_Well)", "n_replicates", "n_objects")
        # Scene s holds objects 1..10+s, so each (plate, well) median is (11 + s) / 2.
        assert res.rows == ((statistics.median((11 + s) / 2 for s in range(5)), 5, 60),)
        by_well = run_query(v, _q(measures=(Measure(c1, "median"),), group_by=("Metadata_Well",), per="replicate"))
        assert {r[0]: r[2] for r in by_well.rows} == {"A01": 2, "A02": 2, "A03": 1}
        assert not any("one replicate" in n for n in by_well.notes)
        both = run_query(v, _q(group_by=("Metadata_Plate", "Metadata_Well"), per="replicate"))
        assert any("one replicate" in n for n in both.notes)
    finally:
        v.close()


def _wells_project(root: Path, wells: list[str | None]) -> Path:
    """A project of :func:`_frame` whose scene ``s`` lies in well ``wells[s]`` (``None``: no well)."""
    root = _project(root)
    table = root / "features" / "features.parquet"
    frame = pd.read_parquet(table)
    scene = frame["scene_id"].str.extract(r"_S(\d+)$")[0].astype(int)
    frame["Metadata_Well"] = pd.array([wells[s] for s in scene], dtype="string")
    frame.to_parquet(table)
    return root


def test_replicate_column_skips_a_well_column_blank_on_every_row(tmp_path):
    """Regression (FU-10): a blank Metadata_Well column was the replicate unit, so per="replicate"
    pooled every object of 5 scenes into one "replicate" with no well."""
    v = open_view(_wells_project(tmp_path / "p", [None] * 5))
    try:
        assert SQ.replicate_column(v) == "scene_key"
        c1 = "gpu_volume_um3_C1_nuclei"
        res = run_query(v, _q(measures=(Measure(c1, "median"),), per="replicate"))
        assert res.columns == (f"median({c1} per scene_key)", "n_replicates", "n_objects")
        assert res.rows == ((statistics.median((11 + s) / 2 for s in range(5)), 5, 60),)
    finally:
        v.close()


def test_replicate_mode_leaves_objects_without_a_well_out(tmp_path):
    """Regression (FU-10): objects with no well became one more replicate, pooled across the scenes
    that lack one (S3 and S4 here read as a fourth well)."""
    v = open_view(_wells_project(tmp_path / "p", ["A01", "A02", "A03", None, None]))
    try:
        c1 = "gpu_volume_um3_C1_nuclei"
        res = run_query(v, _q(measures=(Measure(c1, "median"), Measure(c1, "n_missing")), per="replicate"))
        # Scene s holds objects 1..10+s, so each well's median is (11 + s) / 2; S3 and S4 hold 13 + 14.
        assert res.rows == ((statistics.median((11 + s) / 2 for s in range(3)), 0, 3, 33),)
        assert (res.objects_used, res.objects_excluded_missing) == (33, 27)
        assert "27 objects have no Metadata_Well and were left out" in " ".join(res.notes)
        per_object = run_query(v, _q(measures=(Measure(c1, "median"),)))
        assert per_object.objects_used == 60 and not per_object.notes
    finally:
        v.close()


def test_replicate_mode_note_when_grouping_by_the_replicate(view):
    res = run_query(view, _q(group_by=("scene_key",), per="replicate"))
    assert any("one replicate" in n for n in res.notes)
    assert all(r[-2] == 1 for r in res.rows)


def test_query_table_to_dict_rounds(view):
    d = run_query(view, _q(measures=(Measure("gpu_volume_um3_C0_nuclei", "mean"),))).to_dict()
    assert d["rows"][0][0] == round(d["rows"][0][0], 4 - len(str(int(d["rows"][0][0]))))
    assert d["query"].startswith("mean of gpu_volume_um3_C0_nuclei")
