"""``build_filter_spec`` mapping rail values onto the FilterSpec v2 fields.

Today's control values keep producing the same spec (pinned in test_dashboard_app.py
and test_dashboard_filter_semantics.py); these tests cover the v2 inputs (several
scenes, "All scenes", datasets, object keys, rich numeric rows, more category filters,
per-flag QC) and the two rail values that used to be silently ignored.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.store_filters import (
    QC_EDGE,
    QC_SHORT_TRACK,
    QC_SIZE_OUTLIER,
    CategoricalPredicate,
    FilterSpec,
    NumericPredicate,
    QCPredicate,
)
from bfs2.analytics.track_data import VOLUME_SENTINEL, TrackDataStore, discover_sources
from bfs2.ui.dashboard.filter_spec_builder import build_filter_spec, make_filter_spec_fn
from bfs2.ui.dashboard.modes import ALL_SCENES


def _spec(**kwargs) -> FilterSpec:
    scene = kwargs.pop("scene", "S0")
    numeric = kwargs.pop("numeric_filters", None)
    return build_filter_spec(scene, None, None, None, numeric, None, **kwargs)


# ------------------------------------------------------------------ scenes
@pytest.mark.unit
@pytest.mark.parametrize("scene", [None, "", "(none)", ALL_SCENES, [], [ALL_SCENES], ("(none)", None)])
def test_every_scene_values_add_no_scene_clause(scene):
    spec = _spec(scene=scene)
    assert spec.scene is None
    assert spec.scenes == ()


@pytest.mark.unit
def test_one_scene_stays_in_the_scene_field():
    assert _spec(scene=["Position_S3"]).scene == "Position_S3"
    assert _spec(scene=("S3", "S3")).scenes == ()


@pytest.mark.unit
def test_several_scenes_fill_scenes_in_given_order():
    spec = _spec(scene=["S2", ALL_SCENES, "S10", "S2", "B::S1"])
    assert spec.scene is None
    assert spec.scenes == ("S2", "S10", "B::S1")


# ------------------------------------------------------- datasets and objects
@pytest.mark.unit
def test_datasets_are_sorted_and_deduplicated():
    assert _spec(datasets=["L25", "L3.15", "L25", ""]).datasets == ("L25", "L3.15")
    assert _spec(datasets=None).datasets == ()


@pytest.mark.unit
def test_object_keys_accept_triples_and_mappings():
    keys = [("S1", "2", 7.0), {"scene_key": "S0", "timepoint": 0, "object_id": 3}, ("S1", 2, 7)]
    assert _spec(object_keys=keys).object_keys == (("S0", 0, 3), ("S1", 2, 7))


# ------------------------------------------------------------- numeric rows
@pytest.mark.unit
def test_triples_keep_the_legacy_numeric_ranges():
    spec = _spec(numeric_filters=[("vol", 2.0, 9.0)], numeric_bounds={"vol": (1.0, 9.0)})
    assert spec.numeric_ranges == (("vol", 2.0, 9.0),)
    assert spec.numeric == ()


@pytest.mark.unit
def test_rich_rows_become_numeric_predicates_with_untouched_ends_opened():
    bounds = {"vol": (1.0, 9.0)}
    rows = [
        {"col": "vol", "lo": 1.0, "hi": 5.0, "include_missing": True},
        {"column": "vol", "lo": 2.0, "hi": 8.999, "invert": True},
        NumericPredicate("area", 5.0, 95.0, mode="percentile"),
    ]
    spec = _spec(numeric_filters=rows, numeric_bounds=bounds)
    assert spec.numeric == (
        NumericPredicate("vol", None, 5.0, include_missing=True),
        NumericPredicate("vol", 2.0, None, invert=True),
        NumericPredicate("area", 5.0, 95.0, mode="percentile"),
    )
    assert spec.numeric_ranges == ()


@pytest.mark.unit
@pytest.mark.parametrize(
    "row",
    [
        {"col": "vol", "lo": 1.0, "hi": 9.0, "include_missing": True, "invert": True},
        {"col": "vol", "lo": None, "hi": None},
        {"col": "area", "lo": 0.0, "hi": 100.0, "mode": "percentile"},
    ],
)
def test_untouched_rich_rows_add_no_clause(row):
    assert _spec(numeric_filters=[row], numeric_bounds={"vol": (1.0, 9.0)}).numeric == ()


@pytest.mark.unit
def test_an_unknown_numeric_row_shape_is_refused():
    with pytest.raises(ValueError, match="numeric filter row"):
        _spec(numeric_filters=[("vol", 1.0)])


# ------------------------------------------------------------ categorical
@pytest.mark.unit
def test_category_filter_and_class_chips_are_both_kept():
    spec = build_filter_spec("S0", None, ["G1"], None, None, None, cat_filter=("Metadata_Well", ["A01"]))
    assert spec.classes == ("G1",)
    assert spec.categorical == (CategoricalPredicate("Metadata_Well", ("A01",)),)


@pytest.mark.unit
def test_more_category_filters_accept_tuples_mappings_and_predicates():
    filters = [
        ("Metadata_Well", ["A01", "A02"], True),
        {"col": "scene_id", "values": ["S0"], "include_missing": True},
        CategoricalPredicate("Metadata_Compound", ("DMSO",)),
        ("(none)", ["x"]),
        ("Metadata_Plate", []),
    ]
    spec = _spec(cat_filter=("cell_type", ["a"]), categorical_filters=filters)
    assert spec.categorical == (
        CategoricalPredicate("cell_type", ("a",)),
        CategoricalPredicate("Metadata_Well", ("A01", "A02"), exclude=True),
        CategoricalPredicate("scene_id", ("S0",), include_missing=True),
        CategoricalPredicate("Metadata_Compound", ("DMSO",)),
    )


# ------------------------------------------------------------------ QC flags
@pytest.mark.unit
def test_qc_flag_pairs_take_their_parameters_from_the_rail():
    spec = _spec(
        qc_flags=[(QC_SIZE_OUTLIER, "only"), (QC_SHORT_TRACK, "exclude"), (QC_EDGE, "exclude")],
        outlier_factor=3.0,
        outlier_direction="both",
        min_track_length=5,
        qc_invert=True,
    )
    assert spec.qc == (
        QCPredicate(QC_SIZE_OUTLIER, "only", factor=3.0, direction="both", column=VOLUME_SENTINEL),
        QCPredicate(QC_SHORT_TRACK, "exclude", min_length=5),
        QCPredicate(QC_EDGE, "exclude"),
    )
    # The per-flag predicates replace the combined legacy rule.
    assert (spec.outlier_factor, spec.outlier_col, spec.min_track_length, spec.qc_invert) == (None, None, None, False)


@pytest.mark.unit
def test_qc_flags_drop_include_and_rules_that_can_flag_nothing():
    spec = _spec(
        qc_flags=[(QC_EDGE, "include"), (QC_SIZE_OUTLIER, "exclude"), (QC_SHORT_TRACK, "only")],
        outlier_factor=None,
        min_track_length=1,
    )
    assert spec.qc == ()
    assert spec == FilterSpec(scene="S0")


@pytest.mark.unit
def test_qc_flag_mode_is_the_switch_so_direction_off_means_above():
    spec = _spec(qc_flags=[(QC_SIZE_OUTLIER, "exclude")], outlier_factor=2.5, outlier_direction="off")
    assert spec.qc == (QCPredicate(QC_SIZE_OUTLIER, "exclude", factor=2.5, column=VOLUME_SENTINEL),)


@pytest.mark.unit
def test_qc_flag_mappings_and_predicates_override_the_rail():
    flags = [
        {"flag": QC_SIZE_OUTLIER, "mode": "only", "factor": 4.0, "column": "merge_score"},
        QCPredicate(QC_SHORT_TRACK, "exclude", min_length=3),
        {"flag": QC_EDGE, "column": "gpu_bbox_xmin_C0_cell"},
    ]
    spec = _spec(qc_flags=flags, outlier_factor=2.0, min_track_length=8)
    assert spec.qc == (
        QCPredicate(QC_SIZE_OUTLIER, "only", factor=4.0, column="merge_score"),
        QCPredicate(QC_SHORT_TRACK, "exclude", min_length=3),
        QCPredicate(QC_EDGE, "exclude", column="gpu_bbox_xmin_C0_cell"),
    )


@pytest.mark.unit
def test_without_qc_flags_the_legacy_rule_is_unchanged():
    spec = _spec(outlier_factor=2.5, outlier_direction="above", min_track_length=3, qc_invert=True)
    assert (spec.outlier_factor, spec.outlier_col, spec.min_track_length, spec.qc_invert) == (
        2.5,
        VOLUME_SENTINEL,
        3,
        True,
    )
    assert spec.qc == ()


# ------------------------------------------------------- the closure and a store
def _project(root: Path) -> Path:
    """Eight objects in S0/S1 with a category column; objects 1-4 are G1, 5-8 are M."""
    feat = root / "features"
    feat.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4 + ["S1"] * 4,
            "timepoint": [0] * 8,
            "object_id": list(range(1, 9)),
            "vol": [1.0, 2.0, None, 4.0, 5.0, 6.0, 7.0, 8.0],
            "Metadata_Well": ["A01", "A02", "A01", "A02", "A01", "A02", "A01", "A02"],
        }
    ).to_parquet(feat / "features.parquet")
    cls = root / "classifier_predictions" / "m1"
    cls.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4 + ["S1"] * 4,
            "timepoint": [0] * 8,
            "object_id": list(range(1, 9)),
            "predicted_class": ["G1"] * 4 + ["M"] * 4,
            "confidence": [0.9] * 8,
        }
    ).to_csv(cls / "predictions.csv", index=False)
    return root


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> TrackDataStore:
    return TrackDataStore(discover_sources(_project(tmp_path_factory.mktemp("builder"))), use_cache=False)


def _objects(store, spec: FilterSpec) -> list[int]:
    return sorted(int(o) for o in store.get_table_page(["object_id"], spec=spec, limit=100)["object_id"])


@pytest.mark.unit
def test_class_chips_and_category_filter_narrow_together_on_a_store(store):
    # Regression (filters audit I5): with a class chip selected the category filter
    # was dropped, so this returned G1 objects from both wells.
    spec = build_filter_spec(None, None, ["G1"], None, None, None, cat_filter=("Metadata_Well", ["A01"]))
    assert _objects(store, spec) == [1, 3]


@pytest.mark.unit
def test_all_scenes_value_keeps_every_scene_on_a_store(store):
    # Regression: the rail's ALL_SCENES value was passed through as a scene name
    # and matched nothing.
    assert _objects(store, build_filter_spec(ALL_SCENES, None, None, None, None, None)) == list(range(1, 9))
    assert _objects(store, build_filter_spec(["S1", "S0"], None, ["M"], None, None, None)) == [5, 6, 7, 8]


@pytest.mark.unit
def test_filter_spec_fn_passes_rich_rows_and_v2_values(store):
    fn = make_filter_spec_fn(store, has_confidence=True, size_col="vol")
    spec = fn(
        "S0",
        None,
        [],
        None,
        [{"type": "dv-numfilter", "col": "vol"}],
        [[1.0, 8.0]],  # the untouched slider: no clause
        [0.0, 1.0],
        None,
        [],
        numeric_rows=[{"col": "vol", "lo": 2.0, "hi": 8.0, "include_missing": True}],
        object_keys=[("S0", 0, 1), ("S0", 0, 2), ("S0", 0, 3)],
    )
    assert spec.numeric_ranges == ()
    assert spec.numeric == (NumericPredicate("vol", 2.0, None, include_missing=True),)
    assert spec.object_keys == (("S0", 0, 1), ("S0", 0, 2), ("S0", 0, 3))
    assert _objects(store, spec) == [2, 3]


@pytest.mark.unit
def test_filter_spec_fn_rereads_the_qc_flags_after_a_store_swap():
    """The viewer swaps its store in place (a classifier or "Compare projects" change).

    The QC flags the store can judge were read once for the viewer's life, so after a
    swap to projects with bounding boxes the edge rule the rail now offers was dropped
    from every spec: turning it on hid nothing.
    """

    class _Proxy:
        generation = 0
        flags: tuple[str, ...] = (QC_SIZE_OUTLIER,)

        def available_qc_flags(self):
            return self.flags

    proxy = _Proxy()
    fn = make_filter_spec_fn(proxy, has_confidence=False, size_col=None)

    def edge_flags():
        spec = fn(None, None, [], None, None, None, None, None, None, qc_flags=[(QC_EDGE, "exclude")])
        return [p.flag for p in spec.qc]

    assert edge_flags() == []
    proxy.flags, proxy.generation = (QC_SIZE_OUTLIER, QC_EDGE), 1
    assert edge_flags() == [QC_EDGE]
