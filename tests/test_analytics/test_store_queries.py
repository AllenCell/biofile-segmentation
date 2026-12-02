"""Store summary queries (bfs2.analytics.store_queries) over synthetic projects written into tmp_path."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics import viewer_kpis as vk
from bfs2.analytics.store_queries import SceneIndexEntry
from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources
from bfs2.ui.dashboard.modes import detect_mode

pytestmark = pytest.mark.unit

VOLUME = "gpu_volume_um3_C1_nuclei_Crop"
AREA = "gpu_area_um2_C1_nuclei_Crop"
Z_CENTROID = "gpu_centroid_z_um_C1_nuclei_Crop"


# ---------------------------------------------------------------- project writers


def _write_features(root: Path, frame: pd.DataFrame) -> None:
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(feat / "features.parquet")


def _write_lut(root: Path, scene: str, frame: pd.DataFrame) -> None:
    trk = root / "tracked" / f"Position_{scene}"
    trk.mkdir(parents=True, exist_ok=True)
    frame.assign(scene_id=f"Position_{scene}").to_csv(trk / "object_id_to_track_id.csv", index=False)


def _write_predictions(root: Path, frame: pd.DataFrame) -> None:
    run = root / "classifier_predictions" / "m1"
    run.mkdir(parents=True, exist_ok=True)
    frame.to_csv(run / "predictions.csv", index=False)


def _open(root: Path) -> TrackDataStore:
    return TrackDataStore(discover_sources(root), use_cache=False)


def _tracked_timelapse(root: Path) -> Path:
    """Two scenes x 3 timepoints, two tracks per scene with the SAME ids; S0 track 2 is track 1's daughter."""
    rows = []
    for scene in ("S0", "S1"):
        for tp in range(3):
            for obj, vol in ((1, 100.0 + tp), (2, 200.0 + tp)):
                rows.append({"scene_id": scene, "timepoint": tp, "object_id": obj, VOLUME: vol, Z_CENTROID: 1.0})
    _write_features(root, pd.DataFrame(rows))
    for scene, parent in (("S0", 1), ("S1", -1)):
        lut = pd.DataFrame(
            {
                "timepoint": [tp for tp in range(3) for _ in (1, 2)],
                "object_id": [obj for _ in range(3) for obj in (1, 2)],
                "track_id": [obj for _ in range(3) for obj in (1, 2)],
                "parent_id": [-1 if obj == 1 else parent for _ in range(3) for obj in (1, 2)],
            }
        )
        _write_lut(root, scene, lut)
    return root


def _plate(root: Path) -> Path:
    """12 single-timepoint scenes (S0..S11) on one plate; wells A01..A06, two scenes (sites) per well.

    Objects per scene: 5 + scene index. Classes alternate A/B; every object but one per
    scene has a confidence. ``Metadata_Site`` is numeric, ``Metadata_Plate`` constant.
    """
    rows = []
    for i in range(12):
        for obj in range(5 + i):
            rows.append(
                {
                    "scene_id": f"plate1_S{i}",
                    "timepoint": 0,
                    "object_id": obj + 1,
                    "Metadata_Plate": "P1",
                    "Metadata_Well": f"A{i // 2 + 1:02d}",
                    "Metadata_Site": i % 2,
                    VOLUME: float(10 * (i + 1) + obj),
                    Z_CENTROID: 2.0,
                }
            )
    feats = pd.DataFrame(rows)
    _write_features(root, feats)
    preds = feats[["scene_id", "timepoint", "object_id"]].assign(
        predicted_class=np.where(feats["object_id"] % 2 == 0, "A", "B"),
        confidence=np.where(feats["object_id"] == 1, np.nan, 0.9),
    )
    _write_predictions(root, preds)
    return root


@pytest.fixture(scope="module")
def plate_store(tmp_path_factory):
    store = _open(_plate(tmp_path_factory.mktemp("plate")))
    yield store
    store.close()


@pytest.fixture(scope="module")
def plate_frame(plate_store):
    return plate_store._con.execute("SELECT * FROM merged").fetch_df()


# ---------------------------------------------------------------- dataset_traits


def test_dataset_traits_tracked_timelapse_counts_every_scene_and_lineage(tmp_path):
    store = _open(_tracked_timelapse(tmp_path))
    traits = store.dataset_traits()
    assert (traits.n_objects, traits.n_scenes, traits.max_timepoints) == (12, 2, 3)
    # Track ids 1 and 2 repeat in both scenes: four tracks, not two.
    assert (traits.tracked_scenes, traits.n_tracks) == (2, 4)
    assert traits.has_lineage is True
    assert (traits.has_predictions, traits.has_confidence, traits.class_cols) == (False, False, ())
    assert traits.is_3d is True
    assert traits.size_col == store.size_column() == VOLUME
    assert (detect_mode(traits), traits.dims) == ("tracking", "3d")


def test_dataset_traits_without_parents_has_no_lineage(tmp_path):
    root = _tracked_timelapse(tmp_path)
    lut = root / "tracked" / "Position_S0" / "object_id_to_track_id.csv"
    pd.read_csv(lut).assign(parent_id=-1).to_csv(lut, index=False)
    assert _open(root).dataset_traits().has_lineage is False


def test_dataset_traits_tracked_only_in_a_later_scene_is_tracking(tmp_path):
    rows = [
        {"scene_id": s, "timepoint": tp, "object_id": 1, VOLUME: 5.0} for s in ("S0", "S1", "S2") for tp in range(2)
    ]
    _write_features(tmp_path, pd.DataFrame(rows))
    lut = pd.DataFrame({"timepoint": [0, 1], "object_id": [1, 1], "track_id": [7, 7], "parent_id": [-1, -1]})
    _write_lut(tmp_path, "S2", lut)
    store = _open(tmp_path)
    assert store.scenes()[0] == "S0" and store.track_ids("S0") == []
    traits = store.dataset_traits()
    assert (traits.n_scenes, traits.tracked_scenes, traits.n_tracks) == (3, 1, 1)
    assert detect_mode(traits) == "tracking"


def test_dataset_traits_plate_groups_by_well_and_reads_predictions(plate_store):
    traits = plate_store.dataset_traits()
    assert (traits.n_objects, traits.n_scenes, traits.max_timepoints, traits.tracked_scenes) == (126, 12, 1, 0)
    assert (traits.has_predictions, traits.has_confidence) == (True, True)
    assert traits.class_cols == ("predicted_class",)
    assert traits.well_col == "Metadata_Well"
    # The store reads every Metadata_* column as text (scene_metadata, D6), so Metadata_Site
    # is a grouping like any other annotation; the single-value Metadata_Plate goes behind scene_key.
    assert traits.group_cols == ("Metadata_Well", "Metadata_Site", "scene_key", "Metadata_Plate")
    assert (detect_mode(traits), traits.dims) == ("plate", "3d")


def test_dataset_traits_2d_table_uses_the_area_column(tmp_path):
    rows = [{"scene_id": f"S{i}", "timepoint": 0, "object_id": 1, AREA: 3.0} for i in range(2)]
    _write_features(tmp_path, pd.DataFrame(rows))
    store = _open(tmp_path)
    traits = store.dataset_traits()
    assert traits.is_3d is False
    assert traits.size_col == store.size_column() == AREA
    assert (detect_mode(traits), traits.dims) == ("plate", "2d")


def test_dataset_traits_predicted_class_placeholder_is_not_predictions(tmp_path):
    _write_features(tmp_path, pd.DataFrame({"scene_id": ["S0"], "timepoint": [0], "object_id": [1], VOLUME: [1.0]}))
    store = _open(tmp_path)
    assert "predicted_class" in store.all_columns()
    traits = store.dataset_traits()
    assert (traits.has_predictions, traits.has_confidence, traits.class_cols) == (False, False, ())
    assert detect_mode(traits) == "single"


def test_dataset_traits_keys_scenes_per_dataset(tmp_path):
    rows = [
        {"dataset_id": d, "scene_id": s, "timepoint": tp, "object_id": 1, VOLUME: 1.0}
        for d in ("lab_a", "lab_b")
        for s in ("S0", "S1")
        for tp in range(2)
    ]
    _write_features(tmp_path, pd.DataFrame(rows))
    traits = _open(tmp_path).dataset_traits()
    assert (traits.n_scenes, traits.n_datasets, traits.n_objects) == (4, 2, 8)


def test_dataset_traits_is_memoized(plate_store, monkeypatch):
    first = plate_store.dataset_traits()
    monkeypatch.setattr(plate_store, "_merged_types", lambda: pytest.fail("dataset_traits re-queried the schema"))
    assert plate_store.dataset_traits() == first


class _CountingCon:
    """Records every SQL statement, delegating to the real connection."""

    def __init__(self, con):
        self.con, self.sql = con, []

    def execute(self, sql, *args):
        self.sql.append(sql)
        return self.con.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self.con, name)


def test_dataset_traits_counts_metadata_distinct_values_in_batches(tmp_path, monkeypatch):
    frame = pd.DataFrame({"scene_id": ["S0", "S1", "S2"], "timepoint": 0, "object_id": 1, VOLUME: 1.0})
    for i in range(60):
        frame[f"Metadata_Tag {i}"] = ["x", "y", "y"] if i == 59 else "x"  # names a validated identifier would refuse
    _write_features(tmp_path, frame)
    store = _open(tmp_path)
    counting = _CountingCon(store._con)
    monkeypatch.setattr(store, "_con", counting)
    traits = store.dataset_traits()
    distinct_selects = [s for s in counting.sql if 'COUNT(DISTINCT "Metadata_' in s]
    assert len(distinct_selects) == 2  # 60 columns, at most 50 per SELECT
    # Only the column holding two values ranks before the constant ones.
    assert traits.group_cols[:2] == ("Metadata_Tag 59", "scene_key")


# ---------------------------------------------------------------- run_filtered


def test_run_filtered_returns_the_spec_rows_scope_and_qc_split(plate_store, plate_frame):
    spec = FilterSpec(scene="S11", classes=("A",), outlier_col="__volume__", outlier_factor=1.05)
    rel = plate_store.run_filtered(spec)
    assert isinstance(rel, vk.FilteredRelation)
    scene = plate_frame[plate_frame["scene_key"] == "S11"]
    in_class = scene[scene["predicted_class"] == "A"]
    flagged = in_class[VOLUME] > 1.05 * in_class[VOLUME].median()
    impact = vk.filter_impact(rel)
    assert impact.total == len(scene)
    assert impact.shown == int((~flagged).sum())
    assert impact.hidden_by_filters == len(scene) - len(in_class)
    assert impact.hidden_by_qc == int(flagged.sum())


def test_run_filtered_without_spec_selects_every_row(plate_store):
    impact = vk.filter_impact(plate_store.run_filtered())
    assert impact.shown == impact.total == plate_store.dataset_traits().n_objects


def test_run_filtered_relation_is_safe_beside_store_queries_on_other_threads(plate_store):
    rel = plate_store.run_filtered(FilterSpec(scene="S3"))
    # A DuckDB connection refuses (or answers empty to) a second thread while busy: the relation has its own.
    assert rel.con is not plate_store._con
    errors: list[BaseException] = []

    def kpis():
        try:
            for _ in range(40):
                assert vk.filter_impact(rel).total == 8
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    worker = threading.Thread(target=kpis)
    worker.start()
    for _ in range(40):
        assert plate_store._con.execute("SELECT COUNT(*) FROM merged").fetchone()[0] == 126
    worker.join()
    assert errors == []


# ---------------------------------------------------------------- group_summary


def _site_medians(frame: pd.DataFrame, site_col: str) -> pd.DataFrame:
    return frame.groupby(["Metadata_Plate", "Metadata_Well", site_col])[VOLUME].median().reset_index()


def test_group_summary_well_level_is_the_median_of_site_medians(plate_store, plate_frame):
    out = plate_store.group_summary(VOLUME, (), "median")
    sites = _site_medians(plate_frame, "scene_id")
    ref = sites.groupby(["Metadata_Plate", "Metadata_Well"])[VOLUME].agg(["median", "count"]).reset_index()
    assert out["Metadata_Well"].tolist() == ref["Metadata_Well"].tolist()
    np.testing.assert_allclose(out["value"].to_numpy(), ref["median"].to_numpy())
    assert out["n_sites"].tolist() == [2] * 6
    assert out["n_objects"].sum() == len(plate_frame)


def test_group_summary_ignores_the_scene_and_keeps_other_filters(plate_store, plate_frame):
    everywhere = plate_store.group_summary(VOLUME, (), "count", spec=FilterSpec(classes=("A",)))
    one_scene = plate_store.group_summary(VOLUME, (), "count", spec=FilterSpec(scene="S0", classes=("A",)))
    pd.testing.assert_frame_equal(everywhere, one_scene)
    two_scenes = plate_store.group_summary(VOLUME, (), "count", spec=FilterSpec(scenes=("S0", "S1"), classes=("A",)))
    pd.testing.assert_frame_equal(everywhere, two_scenes)
    in_class = plate_frame[plate_frame["predicted_class"] == "A"]
    assert everywhere["n_objects"].tolist() == in_class.groupby("Metadata_Well").size().tolist()


def test_group_summary_site_level_keys_sites_on_the_raw_scene_column(tmp_path):
    # Two files' scene S0 share scene_key "S0" but are two sites.
    rows = [
        {"scene_id": f"{stem}_S0", "timepoint": 0, "object_id": obj, VOLUME: float(base + obj)}
        for stem, base in (("fileA", 0), ("fileB", 100))
        for obj in range(1, 4)
    ]
    _write_features(tmp_path, pd.DataFrame(rows))
    store = _open(tmp_path)
    by_raw = store.group_summary(VOLUME, (), "median", level="site")
    assert by_raw["scene_id"].tolist() == ["fileA_S0", "fileB_S0"]
    assert by_raw["value"].tolist() == [2.0, 102.0]
    by_key = store.group_summary(VOLUME, (), "median", level="site", site_col="scene_key")
    assert by_key["scene_key"].tolist() == ["S0"]
    assert by_key["n_objects"].tolist() == [6]


def test_group_summary_fraction_positive_by_class(plate_store, plate_frame):
    rule = vk.PositiveSpec(column="predicted_class", kind="class", value="A")
    out = plate_store.group_summary(None, (), "fraction_positive", positive=rule)
    ref = plate_frame.groupby("Metadata_Well")["predicted_class"].apply(lambda s: (s == "A").sum())
    assert out["n_positive"].tolist() == ref.tolist()


def test_group_summary_is_memoized_across_scenes_and_returns_copies(plate_store):
    plate_store._query_cache.clear()
    first = plate_store.group_summary(VOLUME, ["Metadata_Site"], "mean", spec=FilterSpec(scene="S0"))
    first.loc[:, "value"] = -1.0
    again = plate_store.group_summary(VOLUME, ("Metadata_Site",), "mean", spec=FilterSpec(scene="S5"))
    assert (again["value"] > 0).all()
    assert sum(1 for key in plate_store._query_cache if key[0] == "_group_summary") == 1


@pytest.mark.parametrize("level", ["well", "site"])
def test_group_summary_matches_the_dose_response_reference(plate_store, plate_frame, level):
    dr = pytest.importorskip("bfs2.analytics.dose_response")
    rule = dr.PositiveRule("predicted_class", "class", "A")
    for readout in (dr.Readout("median", VOLUME), dr.Readout("count"), dr.Readout("fraction_positive", positive=rule)):
        # The same call run_dose_response makes on the viewer's store.
        out = plate_store.group_summary(readout.feature, [], readout.statistic, spec=None, positive=rule, level=level)
        ref = dr.aggregate_wells(plate_frame, readout, level=level)
        for col in ("value", "n_objects", "n_sites"):
            assert out[col].tolist() == pytest.approx(ref[col].tolist()), (readout.statistic, col)


def test_group_summary_keeps_two_projects_same_named_sites_and_wells_apart(tmp_path):
    """Regression (FU-21): a comparison store keyed sites and wells by scene, plate and well names,
    which repeat across projects, so each project's A01 was one well (and one site) whose value pooled
    both projects' objects."""
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import ProjectEntry

    a = _plate(tmp_path / "a")
    b = tmp_path / "b"
    frame = pd.read_parquet(a / "features" / "features.parquet")
    _write_features(b, frame.assign(**{VOLUME: frame[VOLUME] + 1000.0}))
    entries = [ProjectEntry(root=a, dataset_id="a"), ProjectEntry(root=b, dataset_id="b")]
    store = MultiProjectDataStore(entries, canonicalize_chains=False)
    try:
        wells = store.group_summary(VOLUME, (), "median")
        sites = store.group_summary(VOLUME, (), "count", level="site")
    finally:
        store.close()
    one = _open(a)
    single = one.group_summary(VOLUME, (), "median")
    one.close()
    assert len(wells) == 2 * len(single) == 12
    by_project = wells.set_index(["dataset_id", "Metadata_Well"])["value"]
    for well, value in single.set_index("Metadata_Well")["value"].items():
        assert by_project[("a", well)] == pytest.approx(value)
        assert by_project[("b", well)] == pytest.approx(value + 1000.0)
    assert wells["n_sites"].tolist() == [2] * 12
    assert len(sites) == 24 and sites.groupby("dataset_id")["n_objects"].sum().to_dict() == {"a": 126, "b": 126}


def test_group_summary_without_well_columns_keeps_a_comparison_stores_sites_apart(tmp_path):
    """Regression: with well_cols=() a comparison store made dataset_id the well id, so the default
    level="well" pooled each project's twelve sites into one row instead of returning site rows."""
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import ProjectEntry

    a = _plate(tmp_path / "a")
    b = tmp_path / "b"
    frame = pd.read_parquet(a / "features" / "features.parquet")
    _write_features(b, frame)
    entries = [ProjectEntry(root=a, dataset_id="a"), ProjectEntry(root=b, dataset_id="b")]
    store = MultiProjectDataStore(entries, canonicalize_chains=False)
    try:
        out = store.group_summary(VOLUME, (), "count", well_cols=())
    finally:
        store.close()
    assert len(out) == 24
    assert out.groupby("dataset_id").size().to_dict() == {"a": 12, "b": 12}
    assert out["n_objects"].sum() == 2 * len(frame)


def test_group_summary_rejects_an_unknown_column(plate_store):
    with pytest.raises(ValueError, match="not in merged"):
        plate_store.group_summary("no_such_feature", (), "median")


# ---------------------------------------------------------------- metadata_columns / scene_index


def test_metadata_columns_lists_raw_scene_and_metadata_of_any_type(plate_store):
    assert plate_store.metadata_columns() == ["scene_id", "Metadata_Plate", "Metadata_Well", "Metadata_Site"]


def test_metadata_columns_without_a_raw_scene_column(tmp_path):
    _write_features(tmp_path, pd.DataFrame({"timepoint": [0], "object_id": [1], "metadata_dose": [0.1], VOLUME: [1.0]}))
    assert _open(tmp_path).metadata_columns() == ["metadata_dose"]


def test_scene_index_natural_order_counts_and_well_labels(plate_store):
    index = plate_store.scene_index()
    assert [e.scene for e in index] == plate_store.scenes() == [f"S{i}" for i in range(12)]
    assert [e.n_objects for e in index] == [5 + i for i in range(12)]
    assert index[3] == SceneIndexEntry(
        scene="S3", n_objects=8, label="A02 · S3", scene_ids=("plate1_S3",), plate="P1", well="A02"
    )


def test_scene_index_prefixes_the_plate_when_there_are_several(tmp_path):
    rows = [
        {"scene_id": f"S{i}", "timepoint": 0, "object_id": 1, "Metadata_Plate": p, "Metadata_Well": "B04"}
        for i, p in enumerate(("P1", "P2"))
    ]
    _write_features(tmp_path, pd.DataFrame(rows))
    assert [e.label for e in _open(tmp_path).scene_index()] == ["P1 B04 · S0", "P2 B04 · S1"]


def test_scene_index_keeps_every_raw_name_and_drops_an_ambiguous_well(tmp_path):
    rows = [
        {"scene_id": raw, "timepoint": 0, "object_id": obj, "Metadata_Well": well}
        for raw, well in (("fileB_S0", "A01"), ("fileA_S0", "A02"))
        for obj in (1, 2)
    ]
    _write_features(tmp_path, pd.DataFrame(rows))
    (entry,) = _open(tmp_path).scene_index()
    assert entry == SceneIndexEntry(
        scene="S0", n_objects=4, label="S0", scene_ids=("fileA_S0", "fileB_S0"), plate=None, well=None
    )


def test_scene_index_without_metadata_labels_with_the_scene(tmp_path):
    root = _tracked_timelapse(tmp_path)
    assert [(e.scene, e.n_objects, e.label) for e in _open(root).scene_index()] == [("S0", 6, "S0"), ("S1", 6, "S1")]
