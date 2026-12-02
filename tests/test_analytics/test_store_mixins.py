"""``TrackDataStore`` is composed from the store mixins, so a later package adds a query in a mixin file.

The contract: a method defined on a mixin is a method of every store (and of the viewer's
store proxy, which forwards any attribute), and ``TrackDataStore`` never redefines one, which
would silently shadow the mixin's version.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.store_embedding import StoreEmbeddingMixin
from bfs2.analytics.store_filters import FilterSpec, StoreFiltersMixin
from bfs2.analytics.store_queries import StoreQueriesMixin
from bfs2.analytics.track_data import TrackDataStore, discover_sources

MIXINS = (StoreFiltersMixin, StoreQueriesMixin, StoreEmbeddingMixin)


def _project(root: Path) -> Path:
    feat = root / "features"
    feat.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["S0", "S0", "S1"],
            "timepoint": [0, 0, 0],
            "object_id": [1, 2, 1],
            "gpu_volume_um3_C0_nuclei": [10.0, 20.0, 30.0],
        }
    ).to_parquet(feat / "features.parquet")
    return root


@pytest.mark.unit
def test_track_data_store_is_composed_from_the_store_mixins():
    assert all(issubclass(TrackDataStore, mixin) for mixin in MIXINS)
    assert TrackDataStore._where is StoreFiltersMixin._where


@pytest.mark.unit
@pytest.mark.parametrize("mixin", MIXINS, ids=lambda m: m.__name__)
def test_no_store_mixin_method_is_shadowed_by_track_data_store(mixin):
    own = {name for name in vars(mixin) if not name.startswith("__")}
    shadowed = own & set(vars(TrackDataStore))
    assert not shadowed, (
        f"TrackDataStore redefines {sorted(shadowed)} from {mixin.__name__}, so the mixin's version never runs. "
        f"Keep each store method in one place: delete one of the two definitions."
    )


@pytest.mark.unit
@pytest.mark.parametrize("mixin", [StoreQueriesMixin, StoreEmbeddingMixin], ids=lambda m: m.__name__)
def test_a_method_added_to_a_store_mixin_is_a_store_method(tmp_path, monkeypatch, mixin):
    pytest.importorskip("duckdb")

    def probe_rows(self, scene: str) -> int:
        where, params = self._where(FilterSpec(scene=scene))
        return self._con.execute(f"SELECT COUNT(*) FROM merged WHERE {where}", params).fetchone()[0]

    monkeypatch.setattr(mixin, "probe_rows", probe_rows, raising=False)
    store = TrackDataStore(discover_sources(_project(tmp_path)))
    try:
        assert store.probe_rows("Position_S0") == 2
        assert store.probe_rows("S1") == 1
    finally:
        store.close()
