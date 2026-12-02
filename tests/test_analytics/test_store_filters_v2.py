"""FilterSpec v2 clauses, ``filter_impacts`` and ``column_facts`` on a real store.

Every clause is checked against the same filter written directly in pandas over the
store's ``merged`` table, on synthetic data that carries NULLs (and a genuine NaN), so a
clause that silently drops rows it cannot judge shows up as a set difference.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bfs2.analytics import store_filters
from bfs2.analytics.store_filters import (
    PERCENTILES,
    QC_EDGE,
    QC_SHORT_TRACK,
    QC_SIZE_OUTLIER,
    CategoricalPredicate,
    FilterSpec,
    NumericPredicate,
    QCPredicate,
    spec_scene,
)
from bfs2.analytics.track_data import VOLUME_SENTINEL, TrackDataStore, discover_sources

VOL = "gpu_volume_um3_C0_nuclei_Crop"
FEAT = "gpu_int_mean_C0_nuclei_Crop"
N_SCENES = 12
PER_SCENE = 15
TRACKED_SCENES = (0, 1)
# Image extent (x, y) per dataset in µm; dataset B is cropped with a margin in x.
EXTENT = {"A": (49.5, 39.5), "B": (59.5, 29.5)}


def _bbox(axis: str, end: str, ch: str, comp: str = "nuclei") -> str:
    return f"gpu_bbox_{axis}{end}_um_{ch}_{comp}_Crop"


def _features(rng: np.random.Generator) -> pa.Table:
    rows: dict[str, list] = {k: [] for k in ("scene_id", "dataset_id", "timepoint", "object_id")}
    extra: dict[str, list] = {VOL: [], FEAT: [], "Metadata_Well": [], "Metadata_Site": []}
    boxes: dict[str, list] = {}
    i = 0
    for s in range(N_SCENES):
        dataset = "A" if s < N_SCENES // 2 else "B"
        w, h = EXTENT[dataset]
        for k in range(PER_SCENE):
            rows["scene_id"].append(f"Position_S{s}")
            rows["dataset_id"].append(dataset)
            rows["timepoint"].append(k % 4)
            rows["object_id"].append(s * 100 + k)
            vol = float(rng.lognormal(6.0, 0.3))
            if i % 37 == 5:
                vol *= 8.0  # a few size outliers
            extra[VOL].append(None if i % 9 == 0 else vol)
            extra[FEAT].append(None if i % 7 == 0 else float(rng.normal(100.0, 20.0)))
            extra["Metadata_Well"].append(None if i % 11 == 0 else ["A01", "A02", "B01"][i % 3])
            extra["Metadata_Site"].append(int(i % 3) + 1)
            # Bounding boxes in µm (0.5 µm voxels). Dataset A touches x = 0 and its far
            # x edge; dataset B never starts at x = 0 (a cropped margin).
            x0 = 0.0 if k == 0 and dataset == "A" else float(rng.integers(2 if dataset == "B" else 0, 60)) * 0.5
            x1 = w if k == 1 else min(x0 + 5.0, w - 0.5)
            y0 = 0.0 if k == 2 else float(rng.integers(1, 40)) * 0.5
            y1 = h if k == 3 else min(y0 + 4.0, h - 0.5)
            z0 = float(rng.integers(1, 4)) * 0.5
            for comp, grow in (("nuclei", 0.0), ("cell", 1.0)):
                vals = {"xmin": x0, "xmax": x1 + grow, "ymin": y0, "ymax": y1 + grow, "zmin": z0, "zmax": z0 + 2.0}
                for side, value in vals.items():
                    axis, end = side[0], side[1:]
                    for ch in ("C0", "C1"):
                        # C0 nuclei boxes are missing on every 5th row; C1 still has them.
                        missing = ch == "C0" and comp == "nuclei" and i % 5 == 0
                        boxes.setdefault(_bbox(axis, end, ch, comp), []).append(None if missing else value)
            i += 1
    arrays = {
        "scene_id": pa.array(rows["scene_id"]),
        "dataset_id": pa.array(rows["dataset_id"]),
        "timepoint": pa.array(rows["timepoint"], pa.int64()),
        "object_id": pa.array(rows["object_id"], pa.int64()),
        VOL: pa.array(extra[VOL], pa.float64()),
        # A genuine NaN next to the NULLs (pandas would turn it into a NULL on write).
        FEAT: pa.array(
            [float("nan") if j == 4 else v for j, v in enumerate(extra[FEAT])], pa.float64(), from_pandas=False
        ),
        "Metadata_Well": pa.array(extra["Metadata_Well"]),
        "Metadata_Site": pa.array(extra["Metadata_Site"], pa.int64()),
        **{name: pa.array(vals, pa.float64()) for name, vals in boxes.items()},
    }
    return pa.table(arrays)


def _make_project(root: Path) -> Path:
    rng = np.random.default_rng(7)
    (root / "features").mkdir(parents=True)
    pq.write_table(_features(rng), root / "features" / "features.parquet")
    for s in TRACKED_SCENES:
        trk = root / "tracked" / f"Position_S{s}"
        trk.mkdir(parents=True)
        ks = [k for k in range(PER_SCENE) if k != 14]  # object k=14 stays untracked
        pd.DataFrame(
            {
                "scene_id": [f"Position_S{s}"] * len(ks),
                "timepoint": [k % 4 for k in ks],
                "object_id": [s * 100 + k for k in ks],
                "track_id": [s * 10 + k // 4 for k in ks],
                "parent_id": [-1] * len(ks),
            }
        ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    cls = root / "classifier_predictions" / "m1"
    cls.mkdir(parents=True)
    pred_rows = [(s, k) for s in range(N_SCENES) for k in range(PER_SCENE) if (s * PER_SCENE + k) % 6 != 0]
    pd.DataFrame(
        {
            "scene_id": [f"S{s}" for s, _ in pred_rows],
            "timepoint": [k % 4 for _, k in pred_rows],
            "object_id": [s * 100 + k for s, k in pred_rows],
            "predicted_class": ["G1" if (s + k) % 3 else "M" for s, k in pred_rows],
            "confidence": [round(0.3 + 0.05 * ((s * 7 + k) % 14), 2) for s, k in pred_rows],
        }
    ).to_csv(cls / "predictions.csv", index=False)
    return root


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> TrackDataStore:
    root = _make_project(tmp_path_factory.mktemp("v2proj"))
    return TrackDataStore(discover_sources(root), use_cache=False)


@pytest.fixture(scope="module")
def merged(store) -> pd.DataFrame:
    return store._con.execute("SELECT * FROM merged").fetch_df()


def _keys(df: pd.DataFrame) -> set[tuple[str, int, int]]:
    return set(zip(df["scene_key"], df["timepoint"].astype(int), df["object_id"].astype(int), strict=True))


def _store_keys(store, spec: FilterSpec) -> set[tuple[str, int, int]]:
    return _keys(store.get_table_page(["scene_key", "timepoint", "object_id"], spec=spec, limit=1_000_000))


def _as_text(series: pd.Series) -> pd.Series:
    # Not astype(str): pandas 3 leaves NA as a float NaN there.
    return series.map(lambda v: None if pd.isna(v) else str(v))


def _coalesce(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    out = df[cols[0]]
    for c in cols[1:]:
        out = out.fillna(df[c])
    return out


# ---------------------------------------------------------------- fixture sanity
@pytest.mark.unit
def test_fixture_has_nulls_a_nan_tracks_and_two_datasets(merged):
    assert merged[VOL].isna().sum() > 10
    assert merged[FEAT].isna().sum() > 10
    assert merged["track_id"].notna().sum() > 0 and merged["track_id"].isna().sum() > 0
    assert set(merged["dataset_id"]) == {"A", "B"}
    assert merged["confidence"].isna().sum() > 0


# ------------------------------------------------------------- scope and selection
@pytest.mark.unit
def test_scenes_tuple_matches_pandas_isin(store, merged):
    spec = FilterSpec(scenes=("Position_S2", "S10", "S3"))
    assert _store_keys(store, spec) == _keys(merged[merged["scene_key"].isin({"S2", "S10", "S3"})])


@pytest.mark.unit
def test_composite_scene_matches_only_its_dataset(store, merged):
    spec = FilterSpec(scenes=("B::S7", "A::S7", "S1"))
    # S7 belongs to dataset B, so "A::S7" matches nothing while "B::S7" keeps it.
    expected = merged[((merged["dataset_id"] == "B") & (merged["scene_key"] == "S7")) | (merged["scene_key"] == "S1")]
    assert _store_keys(store, spec) == _keys(expected)
    assert _store_keys(store, FilterSpec(scenes=("A::S7",))) == set()


@pytest.mark.unit
def test_datasets_matches_pandas_isin(store, merged):
    assert _store_keys(store, FilterSpec(datasets=("B",))) == _keys(merged[merged["dataset_id"] == "B"])


@pytest.mark.unit
def test_object_keys_select_exactly_those_objects(store, merged):
    picked = merged.sample(9, random_state=3)
    keys = tuple((f"Position_{s}", int(t), int(o)) for s, t, o in _keys(picked))
    stray = ("S0", 3, 999_999)  # an object that does not exist matches nothing
    assert _store_keys(store, FilterSpec(object_keys=(*keys, stray))) == _keys(picked)


@pytest.mark.unit
def test_object_keys_with_composite_scenes_check_the_dataset(store, merged):
    row = merged[merged["scene_key"] == "S8"].iloc[0]
    key = (int(row["timepoint"]), int(row["object_id"]))
    assert _store_keys(store, FilterSpec(object_keys=(("B::S8", *key),))) == {("S8", *key)}
    assert _store_keys(store, FilterSpec(object_keys=(("A::S8", *key),))) == set()


@pytest.mark.unit
def test_spec_scene_reads_a_single_scenes_entry():
    assert spec_scene(FilterSpec(scenes=("S4",))) == "S4"
    assert spec_scene(FilterSpec(scenes=("S4", "S5"))) is None
    assert spec_scene(FilterSpec(scene="S1", scenes=("S4",))) == "S1"


# ---------------------------------------------------------------------- numeric
def _numeric_ref(df, col, lo, hi, *, include_missing=False, invert=False):
    s = df[col]
    missing = s.isna()
    inside = pd.Series(True, index=df.index)
    if lo is not None:
        inside &= s >= lo
    if hi is not None:
        inside &= s <= hi
    keep = ~inside if invert else inside
    return df[(missing & include_missing) | (~missing & keep)]


@pytest.mark.unit
@pytest.mark.parametrize("include_missing", [False, True])
@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize(("lo", "hi"), [(90.0, 110.0), (None, 95.0), (105.0, None)])
def test_numeric_value_predicate_matches_pandas(store, merged, lo, hi, invert, include_missing):
    spec = FilterSpec(numeric=(NumericPredicate(FEAT, lo, hi, include_missing=include_missing, invert=invert),))
    expected = _numeric_ref(merged, FEAT, lo, hi, include_missing=include_missing, invert=invert)
    assert _store_keys(store, spec) == _keys(expected)


@pytest.mark.unit
def test_numeric_nan_counts_as_missing(store, merged):
    nan_rows = merged[merged[FEAT].isna()]
    keep_missing = FilterSpec(numeric=(NumericPredicate(FEAT, 0.0, None, include_missing=True),))
    assert _keys(nan_rows) <= _store_keys(store, keep_missing)
    drop_missing = FilterSpec(numeric=(NumericPredicate(FEAT, 0.0, None),))
    assert not (_keys(nan_rows) & _store_keys(store, drop_missing))


@pytest.mark.unit
@pytest.mark.parametrize(("lo", "hi"), [(10.0, 90.0), (None, 25.0), (75.0, 100.0)])
def test_percentile_predicate_resolves_project_wide_quantiles(store, merged, lo, hi):
    qlo = None if lo is None else merged[FEAT].quantile(lo / 100.0)
    qhi = None if hi is None or hi >= 100 else merged[FEAT].quantile(hi / 100.0)
    expected = _numeric_ref(merged, FEAT, qlo, qhi)
    spec = FilterSpec(numeric=(NumericPredicate(FEAT, lo, hi, mode="percentile"),))
    assert _store_keys(store, spec) == _keys(expected)
    # Project-wide: narrowing to one scene does not move the bounds.
    scoped = FilterSpec(scene="S3", numeric=(NumericPredicate(FEAT, lo, hi, mode="percentile"),))
    assert _store_keys(store, scoped) == _keys(expected[expected["scene_key"] == "S3"])


@pytest.mark.unit
def test_open_numeric_predicates_add_no_clause(store):
    assert store._where(FilterSpec(numeric=(NumericPredicate(FEAT),))) == ("", [])
    full_pct = FilterSpec(numeric=(NumericPredicate(FEAT, 0.0, 100.0, mode="percentile", invert=True),))
    assert store._where(full_pct) == ("", [])


@pytest.mark.unit
def test_numeric_predicate_refuses_an_unknown_mode(store):
    with pytest.raises(ValueError, match="Invalid NumericPredicate.mode"):
        store._where(FilterSpec(numeric=(NumericPredicate(FEAT, 1.0, 2.0, mode="zscore"),)))


# ------------------------------------------------------------------ categorical
@pytest.mark.unit
@pytest.mark.parametrize("exclude", [False, True])
@pytest.mark.parametrize("include_missing", [False, True])
def test_categorical_predicate_matches_pandas(store, merged, exclude, include_missing):
    values = ("A01", "B01")
    s = _as_text(merged["Metadata_Well"])
    missing = s.isna()
    member = s.isin(values)
    keep = (~missing & (~member if exclude else member)) | (missing & include_missing)
    spec = FilterSpec(categorical=(CategoricalPredicate("Metadata_Well", values, exclude, include_missing),))
    assert _store_keys(store, spec) == _keys(merged[keep])


@pytest.mark.unit
def test_categorical_predicates_and_together_with_the_class_chips(store, merged):
    spec = FilterSpec(
        classes=("G1",),
        categorical=(
            CategoricalPredicate("Metadata_Well", ("A01", "A02")),
            # Written as int64; the store reads every Metadata_* column as text (scene_metadata, D6).
            CategoricalPredicate("Metadata_Site", ("2", "3")),
        ),
    )
    expected = merged[
        (merged["predicted_class"] == "G1")
        & _as_text(merged["Metadata_Well"]).isin(["A01", "A02"])
        & _as_text(merged["Metadata_Site"]).isin(["2", "3"])
    ]
    assert len(expected) > 0
    assert _store_keys(store, spec) == _keys(expected)


@pytest.mark.unit
def test_categorical_predicate_without_values_adds_no_clause(store):
    assert store._where(FilterSpec(categorical=(CategoricalPredicate("Metadata_Well", (), exclude=True),))) == ("", [])


# ------------------------------------------------------------------- confidence
@pytest.mark.unit
@pytest.mark.parametrize(("lo", "hi"), [(0.0, 0.5), (0.5, 1.0), (0.4, 0.6)])
def test_confidence_range_applies_both_ends(store, merged, lo, hi):
    expected = merged[merged["confidence"].between(lo, hi)]
    assert 0 < len(expected) < merged["confidence"].notna().sum()
    assert _store_keys(store, FilterSpec(confidence_range=(lo, hi))) == _keys(expected)


# ---------------------------------------------------------------------------- QC
def _size_ref(df, factor):
    return (df[VOL] > factor * df[VOL].median()).fillna(False)


def _short_ref(df, min_length):
    tracked = df[df["track_id"].notna()]
    lengths = tracked.groupby("track_id")["timepoint"].nunique()
    short = set(lengths[lengths < min_length].index)
    return df["track_id"].isin(short)


def _edge_ref(df, comp="nuclei"):
    flag = pd.Series(False, index=df.index)
    for axis in "xyz":
        lo = _coalesce(df, [_bbox(axis, "min", ch, comp) for ch in ("C0", "C1")])
        hi = _coalesce(df, [_bbox(axis, "max", ch, comp) for ch in ("C0", "C1")])
        for _, idx in df.groupby("dataset_id").groups.items():
            enabled = lo[idx].min() <= 0
            flag[idx] |= (lo[idx] <= 0).fillna(False)
            if enabled:
                flag[idx] |= (hi[idx] >= hi[idx].max()).fillna(False)
    return flag


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["exclude", "only"])
def test_qc_size_outlier_matches_pandas_in_both_modes(store, merged, mode):
    flagged = _size_ref(merged, 2.5)
    assert 0 < flagged.sum() < len(merged)
    spec = FilterSpec(qc=(QCPredicate(QC_SIZE_OUTLIER, mode, factor=2.5, column=VOLUME_SENTINEL),))
    assert _store_keys(store, spec) == _keys(merged[flagged if mode == "only" else ~flagged])


@pytest.mark.unit
def test_qc_size_outlier_median_follows_the_ordinary_filters(store, merged):
    scoped = merged[merged["dataset_id"] == "A"]
    flagged = _size_ref(scoped, 2.0)
    spec = FilterSpec(datasets=("A",), qc=(QCPredicate(QC_SIZE_OUTLIER, "only", factor=2.0),))
    assert _store_keys(store, spec) == _keys(scoped[flagged])


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["exclude", "only"])
def test_qc_short_track_matches_pandas_and_never_flags_untracked_rows(store, merged, mode):
    flagged = _short_ref(merged, 4)
    assert 0 < flagged.sum()
    spec = FilterSpec(qc=(QCPredicate(QC_SHORT_TRACK, mode, min_length=4),))
    assert _store_keys(store, spec) == _keys(merged[flagged if mode == "only" else ~flagged])


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["exclude", "only"])
def test_qc_edge_matches_pandas(store, merged, mode):
    flagged = _edge_ref(merged)
    assert 0 < flagged.sum() < len(merged)
    spec = FilterSpec(qc=(QCPredicate(QC_EDGE, mode),))
    assert _store_keys(store, spec) == _keys(merged[flagged if mode == "only" else ~flagged])


@pytest.mark.unit
def test_qc_edge_skips_an_axis_no_object_starts_at_zero(store, merged):
    # Dataset B never starts at x = 0, so its widest-x objects are not flagged.
    b = merged[merged["dataset_id"] == "B"]
    hi = _coalesce(b, [_bbox("x", "max", ch) for ch in ("C0", "C1")])
    widest = b[hi >= hi.max()]
    assert len(widest) > 0
    flagged = _store_keys(store, FilterSpec(datasets=("B",), qc=(QCPredicate(QC_EDGE, "only"),)))
    lo_y = _coalesce(widest, [_bbox("y", "min", ch) for ch in ("C0", "C1")])
    hi_y = _coalesce(widest, [_bbox("y", "max", ch) for ch in ("C0", "C1")])
    y_hi_all = _coalesce(b, [_bbox("y", "max", ch) for ch in ("C0", "C1")]).max()
    not_y_edge = widest[(lo_y > 0) & (hi_y < y_hi_all)]
    assert len(not_y_edge) > 0
    assert not (_keys(not_y_edge) & flagged)


@pytest.mark.unit
def test_qc_edge_column_hint_picks_the_cell_boxes(store, merged):
    flagged = _edge_ref(merged, comp="cell")
    hint = _bbox("x", "min", "C1", "cell")
    spec = FilterSpec(qc=(QCPredicate(QC_EDGE, "only", column=hint),))
    assert _store_keys(store, spec) == _keys(merged[flagged])


@pytest.mark.unit
def test_qc_only_flags_keep_the_union_and_exclude_flags_and_together(store, merged):
    size = _size_ref(merged, 2.5)
    edge = _edge_ref(merged)
    short = _short_ref(merged, 4)
    only = FilterSpec(
        qc=(QCPredicate(QC_SIZE_OUTLIER, "only", factor=2.5), QCPredicate(QC_EDGE, "only")),
    )
    assert _store_keys(store, only) == _keys(merged[size | edge])
    exclude = FilterSpec(
        qc=(QCPredicate(QC_SIZE_OUTLIER, "exclude", factor=2.5), QCPredicate(QC_SHORT_TRACK, "exclude", min_length=4)),
    )
    assert _store_keys(store, exclude) == _keys(merged[~size & ~short])
    mixed = FilterSpec(qc=(QCPredicate(QC_EDGE, "only"), QCPredicate(QC_SHORT_TRACK, "exclude", min_length=4)))
    assert _store_keys(store, mixed) == _keys(merged[edge & ~short])


@pytest.mark.unit
def test_qc_include_mode_adds_no_clause(store):
    assert store._where(FilterSpec(qc=(QCPredicate(QC_EDGE, "include"),))) == ("", [])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pred", "message"),
    [
        (QCPredicate("saturated"), "Invalid QCPredicate.flag"),
        (QCPredicate(QC_EDGE, "hide"), "Invalid QCPredicate.mode"),
        (QCPredicate(QC_SIZE_OUTLIER), "needs a positive factor"),
        (QCPredicate(QC_SHORT_TRACK), "needs min_length"),
        (QCPredicate(QC_EDGE, column=VOL), "is not a gpu_bbox_\\* column"),
    ],
)
def test_qc_predicate_refuses_bad_values(store, pred, message):
    with pytest.raises(ValueError, match=message):
        store._where(FilterSpec(qc=(pred,)))


def _tracked_scenes_project(root: Path, tracks: dict[str, dict[int, list[int]]]) -> Path:
    """One object per (scene, track, timepoint); ``tracks`` maps a scene to ``{track_id: timepoints}``.

    Track ids restart at 1 in every scene, as the tracker numbers them.
    """
    rows, luts = [], {}
    for scene, by_track in tracks.items():
        lut = []
        for track, timepoints in by_track.items():
            for t in timepoints:
                rows.append({"scene_id": f"Position_{scene}", "timepoint": t, "object_id": track, VOL: 100.0})
                lut.append({"scene_id": f"Position_{scene}", "timepoint": t, "object_id": track, "track_id": track})
        luts[scene] = lut
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "features" / "features.parquet")
    for scene, lut in luts.items():
        folder = root / "tracked" / f"Position_{scene}"
        folder.mkdir(parents=True)
        pd.DataFrame(lut).assign(parent_id=-1).to_csv(folder / "object_id_to_track_id.csv", index=False)
    return root


def _count(store, spec: FilterSpec) -> int:
    where, params = store._where(spec)
    return int(store._con.execute(f"SELECT COUNT(*) FROM merged WHERE {where}", params).fetchone()[0])


@pytest.mark.unit
def test_qc_short_track_counts_each_scenes_track_apart(tmp_path):
    # Regression: tracks were grouped by track_id alone, so S0's one-frame track 1 borrowed
    # the frames of S1's track 1 and was never flagged (and S1's short track 2 hid behind
    # S0's long one); the scene chip's leave-one-out impact came out negative.
    root = _tracked_scenes_project(tmp_path / "p", {"S0": {1: [0], 2: [0, 1, 2]}, "S1": {1: [0, 1, 2], 2: [0]}})
    scenes = TrackDataStore(discover_sources(root), use_cache=False)
    try:
        short = {("S0", 0, 1), ("S1", 0, 2)}
        every = _store_keys(scenes, FilterSpec())
        assert len(every) == 8
        for spec in (
            FilterSpec(qc=(QCPredicate(QC_SHORT_TRACK, "exclude", min_length=2),)),
            FilterSpec(min_track_length=2),
        ):
            assert _store_keys(scenes, spec) == every - short
        only = FilterSpec(qc=(QCPredicate(QC_SHORT_TRACK, "only", min_length=2),))
        assert _store_keys(scenes, only) == short
        assert scenes.filter_impacts(only) == {"qc:only": 6}
        in_s0 = FilterSpec(scene="S0", qc=(QCPredicate(QC_SHORT_TRACK, "exclude", min_length=2),))
        assert _count(scenes, in_s0) == 3
        assert scenes.filter_impacts(in_s0) == {"scene": 6 - 3, "qc:short_track": 1}
    finally:
        scenes.close()


@pytest.mark.unit
def test_qc_short_track_counts_each_projects_track_apart(tmp_path):
    # In a comparison every project's scene S0 holds a track 1; project A's lasts one frame.
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import ProjectEntry

    a = _tracked_scenes_project(tmp_path / "A", {"S0": {1: [0]}})
    b = _tracked_scenes_project(tmp_path / "B", {"S0": {1: [0, 1, 2]}})
    projects = MultiProjectDataStore([ProjectEntry(root=a, dataset_id="A"), ProjectEntry(root=b, dataset_id="B")])
    try:
        exclude = FilterSpec(qc=(QCPredicate(QC_SHORT_TRACK, "exclude", min_length=2),))
        assert _count(projects, exclude) == 3
        assert projects.filter_impacts(exclude) == {"qc:short_track": 1}
        only = FilterSpec(qc=(QCPredicate(QC_SHORT_TRACK, "only", min_length=2),))
        rows = projects.get_table_page(["dataset_id", "timepoint"], spec=only)
        assert rows.values.tolist() == [["A", 0]]
        in_a = FilterSpec(scene="A::S0", qc=(QCPredicate(QC_SHORT_TRACK, "only", min_length=2),))
        assert projects.filter_impacts(in_a) == {"scene": 0, "qc:only": 0}
    finally:
        projects.close()


def _sized_project(root: Path, sizes: list[float | None]) -> TrackDataStore:
    """One scene of objects with the given sizes; NaN stays NaN (``from_pandas=False``)."""
    (root / "features").mkdir(parents=True)
    n = len(sizes)
    table = pa.table(
        {
            "scene_id": ["S0"] * n,
            "timepoint": pa.array([0] * n, pa.int64()),
            "object_id": pa.array(range(n), pa.int64()),
            VOL: pa.array(sizes, pa.float64(), from_pandas=False),
        }
    )
    pq.write_table(table, root / "features" / "features.parquet")
    return TrackDataStore(discover_sources(root), use_cache=False)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("direction", "flagged"),
    [("above", {3}), ("below", set()), ("both", {3})],
)
def test_qc_size_outlier_treats_a_nan_size_as_missing(tmp_path, direction, flagged):
    # Regression: DuckDB orders NaN above every number, so a NaN size was an "above" outlier,
    # and NaN sizes made the median NaN: then every real size read as a "below" outlier
    # and the genuine 1000 µm³ outlier was missed.
    nan = float("nan")
    sized = _sized_project(tmp_path / "p", [100.0, 100.0, 100.0, 1000.0, nan, nan, nan, nan, None])
    try:
        for qc in (
            FilterSpec(qc=(QCPredicate(QC_SIZE_OUTLIER, "only", factor=2.0, direction=direction),)),
            FilterSpec(outlier_col=VOLUME_SENTINEL, outlier_factor=2.0, outlier_direction=direction, qc_invert=True),
        ):
            assert {int(o) for _, _, o in _store_keys(sized, qc)} == flagged
        exclude = FilterSpec(qc=(QCPredicate(QC_SIZE_OUTLIER, "exclude", factor=2.0, direction=direction),))
        assert _count(sized, exclude) == 9 - len(flagged)
    finally:
        sized.close()


# ------------------------------------------------------------ store without extras
def _plain_project(root: Path) -> Path:
    """Six untracked objects in one scene, no bounding boxes, no dataset_id; ``spread`` holds infinities."""
    (root / "features").mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 6,
            "timepoint": [0] * 6,
            "object_id": [1, 2, 3, 4, 5, 6],
            "size": [1.0, 2.0, None, 4.0, 5.0, 6.0],
            "kind": ["a", "a", "b", "b", None, "c"],
            "spread": [1.0, 2.0, float("inf"), None, float("-inf"), 3.0],
        }
    ).to_parquet(root / "features" / "features.parquet")
    return root


@pytest.fixture(scope="module")
def plain_store(tmp_path_factory) -> TrackDataStore:
    return TrackDataStore(discover_sources(_plain_project(tmp_path_factory.mktemp("plain"))), use_cache=False)


@pytest.mark.unit
def test_edge_flag_on_a_table_without_boxes_flags_nothing(plain_store):
    assert plain_store.edge_bbox_axes() == {}
    assert plain_store._where(FilterSpec(qc=(QCPredicate(QC_EDGE, "exclude"),))) == ("", [])
    only = FilterSpec(qc=(QCPredicate(QC_EDGE, "only"),))
    assert plain_store.get_table_page(["object_id"], spec=only, limit=100).empty


@pytest.mark.unit
@pytest.mark.parametrize(
    "spec", [FilterSpec(datasets=("A",)), FilterSpec(scenes=("A::S0",)), FilterSpec(object_keys=(("A::S0", 0, 1),))]
)
def test_dataset_clauses_need_a_multi_project_store(plain_store, spec):
    with pytest.raises(ValueError, match="needs a multi-project store"):
        plain_store._where(spec)


@pytest.mark.unit
def test_available_qc_flags(store, plain_store):
    assert store.available_qc_flags() == (QC_SIZE_OUTLIER, QC_SHORT_TRACK, QC_EDGE)
    assert plain_store.available_qc_flags() == ()


@pytest.mark.unit
def test_edge_bbox_axes_prefers_nuclei_and_coalesces_channels(store):
    axes = store.edge_bbox_axes()
    assert set(axes) == {"x", "y", "z"}
    lo, hi = axes["x"]
    assert lo == f'COALESCE("{_bbox("x", "min", "C0")}", "{_bbox("x", "min", "C1")}")'
    assert hi == f'COALESCE("{_bbox("x", "max", "C0")}", "{_bbox("x", "max", "C1")}")'


# ---------------------------------------------------------------- filter_impacts
class _RecordingCon:
    def __init__(self, con) -> None:
        self.con = con
        self.sql: list[str] = []

    def execute(self, sql, *args):
        self.sql.append(sql)
        return self.con.execute(sql, *args)


@pytest.mark.unit
def test_filter_impacts_leave_one_out_counts_hand_computed(plain_store):
    # size >= 2 removes objects 1 and 3 (NULL); kind in (a, b) removes 5 (NULL) and 6.
    # With both: kept {2, 4}. Without the size row: {1, 2, 3, 4} -> removes 2.
    # Without the kind row: {2, 4, 5, 6} -> removes 2.
    spec = FilterSpec(
        numeric=(NumericPredicate("size", 2.0, None),),
        categorical=(CategoricalPredicate("kind", ("a", "b")),),
    )
    assert plain_store.filter_impacts(spec) == {"categorical:kind": 2, "numeric:size": 2}
    assert plain_store.filter_impacts(FilterSpec()) == {}


@pytest.mark.unit
def test_filter_impacts_match_separate_counts(store, merged):
    spec = FilterSpec(
        datasets=("A",),
        classes=("G1",),
        confidence_range=(0.4, 1.0),
        numeric=(NumericPredicate(FEAT, 50.0, None, mode="percentile"),),
        categorical=(CategoricalPredicate("Metadata_Well", ("A01", "A02"), include_missing=True),),
        qc=(
            QCPredicate(QC_SIZE_OUTLIER, "exclude", factor=2.0),
            QCPredicate(QC_SHORT_TRACK, "exclude", min_length=4),
            QCPredicate(QC_EDGE, "only"),
        ),
    )
    impacts = store.filter_impacts(spec)
    assert list(impacts) == [
        "classes",
        "confidence",
        "datasets",
        "categorical:Metadata_Well",
        f"numeric:{FEAT}",
        "qc:size_outlier",
        "qc:short_track",
        "qc:only",
    ]
    size, short, edge = spec.qc
    without = {
        "classes": replace(spec, classes=()),
        "datasets": replace(spec, datasets=()),
        "confidence": replace(spec, confidence_range=None),
        "categorical:Metadata_Well": replace(spec, categorical=()),
        f"numeric:{FEAT}": replace(spec, numeric=()),
        "qc:size_outlier": replace(spec, qc=(short, edge)),
        "qc:short_track": replace(spec, qc=(size, edge)),
        "qc:only": replace(spec, qc=(size, short)),
    }
    kept = len(_store_keys(store, spec))
    assert kept > 0
    assert impacts == {key: len(_store_keys(store, other)) - kept for key, other in without.items()}
    # The short-track rule removes rows here: its per-scope track lengths are precomputed,
    # unlike in the separate counts (a subquery) it is compared with.
    assert impacts["qc:short_track"] > 0 and impacts["datasets"] > 0, impacts


@pytest.mark.unit
def test_filter_impacts_can_be_computed_for_some_keys_only(store, merged):
    spec = FilterSpec(
        classes=("G1",),
        numeric=(NumericPredicate(FEAT, 50.0, None, mode="percentile"),),
        qc=(QCPredicate(QC_EDGE, "exclude"),),
    )
    every = store.filter_impacts(spec)
    some = store.filter_impacts(spec, keys=["qc:edge", "not-a-clause"])
    assert some == {"qc:edge": every["qc:edge"]}
    assert store.filter_impacts(spec, keys=[]) == {}


@pytest.mark.unit
def test_filter_impacts_count_the_legacy_combined_qc_rule_once(store):
    spec = FilterSpec(outlier_col=VOLUME_SENTINEL, outlier_factor=2.0, min_track_length=4)
    impacts = store.filter_impacts(spec)
    assert list(impacts) == ["qc"]
    assert impacts["qc"] == store.summary_stats(VOL)["n_objects"] - store.summary_stats(VOL, spec)["n_objects"]


@pytest.mark.unit
def test_filter_impacts_name_repeated_clauses_apart(plain_store):
    spec = FilterSpec(numeric=(NumericPredicate("size", 2.0, None), NumericPredicate("size", None, 5.0)))
    assert list(plain_store.filter_impacts(spec)) == ["numeric:size", "numeric:size#2"]


@pytest.mark.unit
def test_filter_impacts_batch_many_clauses(plain_store, monkeypatch):
    monkeypatch.setattr(store_filters, "_MAX_EXPRS_PER_SELECT", 2)
    spec = FilterSpec(numeric=tuple(NumericPredicate("size", float(lo), None) for lo in (1, 2, 3, 5)))
    # Five counts (all + four leave-one-out) in three SELECTs. size >= 5 keeps {5, 6};
    # only dropping that bound changes the result (size >= 3 also keeps object 4).
    plain_store.all_columns()  # its one-time DESCRIBE, else recorded when this test runs first
    recorder = _RecordingCon(plain_store._con)
    monkeypatch.setattr(plain_store, "_con", recorder)
    assert plain_store.filter_impacts(spec) == {
        "numeric:size": 0,
        "numeric:size#2": 0,
        "numeric:size#3": 0,
        "numeric:size#4": 1,
    }
    assert [sql.count("COUNT(*)") for sql in recorder.sql] == [2, 2, 1]


# ------------------------------------------------------------------ column_facts
@pytest.mark.unit
@pytest.mark.parametrize("col", [FEAT, VOL])
def test_column_facts_match_pandas(store, merged, col):
    facts = store.column_facts(col, bins=10)[col]
    s = merged[col].astype("float64")
    finite = s.dropna()
    assert facts.numeric
    assert facts.n_rows == len(merged)
    assert facts.n_missing == int(s.isna().sum())
    assert facts.n_distinct == finite.nunique()
    assert facts.min == pytest.approx(finite.min())
    assert facts.max == pytest.approx(finite.max())
    assert [p for p, _ in facts.percentiles] == list(PERCENTILES)
    for p, value in facts.percentiles:
        assert value == pytest.approx(finite.quantile(p / 100.0)), p
    counts, edges = np.histogram(finite, bins=10, range=(finite.min(), finite.max()))
    assert facts.hist_counts == tuple(int(c) for c in counts)
    assert facts.hist_edges == pytest.approx(tuple(edges))


@pytest.mark.unit
# Metadata_Site is written as int64 but read as text, like every Metadata_* column (scene_metadata, D6).
@pytest.mark.parametrize("col", ["Metadata_Well", "Metadata_Site"])
def test_column_facts_of_a_text_column_carry_counts_only(store, merged, col):
    facts = store.column_facts([col])[col]
    assert not facts.numeric
    assert facts.n_missing == int(merged[col].isna().sum())
    assert facts.n_distinct == 3
    assert facts.min is None and facts.percentiles == () and facts.hist_counts == ()


@pytest.mark.unit
def test_column_facts_constant_and_skipped_histograms(plain_store):
    facts = plain_store.column_facts(["object_id", "size"], bins=0)
    assert facts["size"].hist_counts == ()
    one = plain_store.column_facts("timepoint")["timepoint"]
    assert (one.min, one.max) == (0.0, 0.0)
    assert one.hist_edges == (0.0, 0.0) and one.hist_counts == (6,)


@pytest.mark.unit
def test_column_facts_leave_infinities_out_of_the_value_statistics(plain_store):
    facts = plain_store.column_facts("spread", bins=2)["spread"]
    assert (facts.n_missing, facts.n_distinct, facts.min, facts.max) == (1, 5, 1.0, 3.0)
    assert dict(facts.percentiles)[50.0] == pytest.approx(2.0)
    assert facts.hist_edges == (1.0, 2.0, 3.0) and facts.hist_counts == (1, 2)


@pytest.mark.unit
def test_column_facts_refuses_an_unknown_column(plain_store):
    with pytest.raises(ValueError, match="Unknown column"):
        plain_store.column_facts(["size", "not_a_column"])


@pytest.mark.unit
def test_column_facts_batches_wide_tables(tmp_path):
    n_cols = 120
    (tmp_path / "features").mkdir()
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({f"f{i:03d}": rng.normal(size=40) for i in range(n_cols)})
    frame.insert(0, "object_id", range(40))
    frame.insert(0, "timepoint", 0)
    frame.insert(0, "scene_id", "S0")
    frame.to_parquet(tmp_path / "features" / "features.parquet")
    wide = TrackDataStore(discover_sources(tmp_path), use_cache=False)
    recorder = _RecordingCon(wide._con)
    wide._con = recorder
    cols = [f"f{i:03d}" for i in range(n_cols)]
    facts = wide.column_facts(cols)
    assert list(facts) == cols
    assert facts["f077"].min == pytest.approx(frame["f077"].min())
    selects = [s for s in recorder.sql if s.startswith("SELECT")]
    assert len(selects) == 6  # 3 stats scans + 3 histogram scans for 120 columns
    assert all(s.count("quantile_cont(") <= 50 and s.count("histogram(") <= 50 for s in selects)
    recorder.sql.clear()
    wide.column_facts(cols[:5])  # memoized
    assert not [s for s in recorder.sql if s.startswith("SELECT")]
