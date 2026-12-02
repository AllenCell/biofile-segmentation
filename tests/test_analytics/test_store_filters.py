"""The filter seam of the Data Viewer store: ``FilterSpec`` helpers and ``StoreFiltersMixin._where``.

``_where`` is exercised here on a minimal host that provides only ``_resolve_outlier_col`` and
``all_columns``, which is everything the mixin needs from the store for these clauses; its row
semantics on a real store are
covered by ``tests/test_track_data.py`` and ``tests/test_track_data_filter_semantics.py``.
"""

from __future__ import annotations

import pytest

from bfs2.analytics.store_filters import (
    FilterSpec,
    StoreFiltersMixin,
    _merge_spec,
    outlier_rows_spec,
    spec_scene,
    without_track_ids,
)

SENTINEL = "__volume__"


class _Host(StoreFiltersMixin):
    """The least a store must provide to compile a spec: the outlier-column resolver and its columns."""

    def __init__(self, size_col: str | None = "vol_um3") -> None:
        self.size_col = size_col
        self.asked: list[str | None] = []

    def _resolve_outlier_col(self, col: str | None) -> str | None:
        self.asked.append(col)
        return self.size_col if col == SENTINEL else col

    def all_columns(self) -> list[str]:
        return ["scene_key", "timepoint", "track_id", "vol_um3"]


# --- spec helpers -------------------------------------------------------------


@pytest.mark.unit
def test_merge_spec_seeds_a_fresh_spec_from_the_keyword_arguments():
    assert _merge_spec(None, scene="S2", track_ids=[3, 1]) == FilterSpec(scene="S2", track_ids=(3, 1))


@pytest.mark.unit
def test_merge_spec_keyword_arguments_override_the_spec_and_keep_its_other_fields():
    spec = FilterSpec(scene="S0", track_ids=(9,), classes=("G1",))
    merged = _merge_spec(spec, scene="S1")
    assert merged == FilterSpec(scene="S1", track_ids=(9,), classes=("G1",))


@pytest.mark.unit
def test_merge_spec_without_overrides_returns_the_same_spec():
    spec = FilterSpec(scene="S0")
    assert _merge_spec(spec) is spec
    assert _merge_spec(None) == FilterSpec()


@pytest.mark.unit
@pytest.mark.parametrize("scene", [None, "", "S4", "Position_S4"])
def test_spec_scene_returns_the_scene_as_given(scene):
    assert spec_scene(FilterSpec(scene=scene)) == scene


@pytest.mark.unit
def test_without_track_ids_drops_only_the_track_filter():
    spec = FilterSpec(scene="S0", track_ids=(1, 2), classes=("G1",), min_track_length=3, qc_invert=True)
    assert without_track_ids(spec) == FilterSpec(scene="S0", classes=("G1",), min_track_length=3, qc_invert=True)
    assert spec.track_ids == (1, 2)  # the input is a frozen spec, never mutated


@pytest.mark.unit
def test_outlier_rows_spec_shows_only_the_rows_the_outlier_rule_flags():
    spec = outlier_rows_spec(SENTINEL, 2.5, "both", "S1")
    assert spec == FilterSpec(
        scene="S1", outlier_col=SENTINEL, outlier_factor=2.5, outlier_direction="both", qc_invert=True
    )
    assert outlier_rows_spec("c", 3.0) == FilterSpec(outlier_col="c", outlier_factor=3.0, qc_invert=True)


# --- StoreFiltersMixin._where -------------------------------------------------


@pytest.mark.unit
def test_where_on_an_empty_spec_selects_everything():
    assert _Host()._where(FilterSpec()) == ("", [])


@pytest.mark.unit
def test_where_normalizes_the_scene_to_its_token():
    assert _Host()._where(FilterSpec(scene="Position_S3")) == ("scene_key = ?", ["S3"])


@pytest.mark.unit
def test_where_resolves_the_volume_sentinel_through_the_host():
    host = _Host(size_col="gpu_area_um2_C0")
    where, params = host._where(FilterSpec(scene="S0", outlier_col=SENTINEL, outlier_factor=2.0))
    assert host.asked == [SENTINEL]
    # A NaN size is missing: it is never flagged and never reaches the median.
    assert where == (
        'scene_key = ? AND NOT (COALESCE(NOT isnan("gpu_area_um2_C0") AND "gpu_area_um2_C0" > ? * '
        '(SELECT median("gpu_area_um2_C0") FILTER (WHERE NOT isnan("gpu_area_um2_C0")) '
        "FROM merged WHERE scene_key = ?), FALSE))"
    )
    assert params == ["S0", 2.0, "S0"]


@pytest.mark.unit
def test_where_skips_the_outlier_rule_when_the_host_has_no_size_column():
    assert _Host(size_col=None)._where(FilterSpec(outlier_col=SENTINEL, outlier_factor=2.0)) == ("", [])


@pytest.mark.unit
def test_where_inverted_qc_keeps_only_the_flagged_rows():
    where, params = _Host()._where(FilterSpec(min_track_length=4, qc_invert=True))
    # A track is its id within its scene: each scene's tracker numbers from 1.
    assert where == (
        "(COALESCE((scene_key, track_id) IN (SELECT scene_key, track_id FROM merged WHERE track_id IS NOT NULL "
        "GROUP BY scene_key, track_id HAVING COUNT(DISTINCT timepoint) < ?), FALSE))"
    )
    assert params == [4]


@pytest.mark.unit
def test_where_refuses_an_unknown_outlier_direction():
    with pytest.raises(ValueError, match="Invalid outlier_direction: 'sideways'"):
        _Host()._where(FilterSpec(outlier_col="vol_um3", outlier_factor=2.0, outlier_direction="sideways"))


@pytest.mark.unit
def test_where_refuses_an_unsafe_column_name():
    with pytest.raises(ValueError, match="Invalid column name"):
        _Host()._where(FilterSpec(classes=("x",), classes_column='c"; DROP TABLE merged;--'))
