"""Server-side Data Viewer exports on a real store: no row cap, every column, exact group statistics.

Every number is compared with the same computation in pandas over the store's own
``merged`` rows, on synthetic plates large enough to cross the viewer's old 500- and
20,000-row table caps.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics.store_filters import FilterSpec
from bfs2.analytics.table_export import (
    EXPORT_DOWNLOAD_MAX_BYTES,
    ExportedTable,
    class_fractions_table,
    download_allowed,
    export_filtered,
    export_relation,
    format_bytes,
    summarize_groups,
    summary_group_columns,
    write_frame,
)
from bfs2.analytics.track_data import TrackDataStore, discover_sources

pytest.importorskip("duckdb")

VOL = "gpu_volume_um3_C0"
FEAT = "gpu_int_mean_C1"
CLASSES = ("interphase", "mitotic", "apoptotic")


def _plate(root: Path, *, n_scenes: int = 6, per_scene: int = 40, wells: bool = False, seed: int = 0) -> TrackDataStore:
    """A classified, untracked plate: ``n_scenes`` scenes of ``per_scene`` objects (some NaN volumes)."""
    rng = np.random.default_rng(seed)
    n = n_scenes * per_scene
    scenes = np.repeat([f"S{s}" for s in range(n_scenes)], per_scene)
    frame = pd.DataFrame(
        {
            "scene_id": scenes,
            "timepoint": np.zeros(n, dtype=int),
            "object_id": np.tile(np.arange(1, per_scene + 1), n_scenes),
            VOL: rng.lognormal(6.0, 0.3, n),
            FEAT: rng.normal(100.0, 15.0, n),
        }
    )
    frame.loc[frame.index % 17 == 3, VOL] = np.nan
    if wells:
        # Two scenes (sites) per well.
        frame["Metadata_Well"] = [f"B{int(s[1:]) // 2 + 1:02d}" for s in scenes]
    feat = root / "features"
    feat.mkdir(parents=True)
    frame.to_parquet(feat / "features.parquet")
    cls = root / "classifier_predictions" / "m1"
    cls.mkdir(parents=True)
    labels = rng.choice(CLASSES, size=n, p=[0.8, 0.15, 0.05]).astype(object)
    labels[::23] = None
    pd.DataFrame(
        {
            "scene_id": scenes,
            "timepoint": 0,
            "object_id": frame["object_id"],
            "predicted_class": labels,
            "confidence": rng.uniform(0.3, 1.0, n),
        }
    ).to_csv(cls / "predictions.csv", index=False)
    return TrackDataStore(discover_sources(root))


def _merged(store: TrackDataStore, spec: FilterSpec | None = None) -> pd.DataFrame:
    rel = store.run_filtered(spec)
    return rel.fetch_df(*rel.select("*"))


@pytest.mark.unit
def test_export_filtered_writes_every_row_and_column_past_the_old_caps(tmp_path):
    store = _plate(tmp_path / "p", n_scenes=5, per_scene=4_200)  # 21,000 rows > the 20,000 object cap
    out = export_filtered(store, tmp_path / "out" / "rows.csv")
    assert isinstance(out, ExportedTable) and out.fmt == "csv"
    written = pd.read_csv(out.path)
    assert out.n_rows == len(written) == 21_000
    assert list(written.columns) == store.all_columns() and out.n_cols == len(store.all_columns())
    assert out.n_bytes == out.path.stat().st_size
    assert b"\r\n" not in out.path.read_bytes()
    assert not list(out.path.parent.glob("*.partial"))


@pytest.mark.unit
def test_export_filtered_follows_the_filter_spec(tmp_path):
    store = _plate(tmp_path / "p", per_scene=600)
    spec = FilterSpec(scene="S2", classes=("mitotic",))
    out = export_filtered(store, tmp_path / "mitotic.csv", spec=spec, columns=["scene_key", "object_id", VOL])
    expected = _merged(store, spec)
    assert out.n_rows == len(expected) > 0 and out.n_cols == 3
    written = pd.read_csv(out.path)
    assert set(written["scene_key"]) == {"S2"}
    assert sorted(written["object_id"]) == sorted(expected["object_id"])


@pytest.mark.unit
def test_export_filtered_parquet_round_trips(tmp_path):
    store = _plate(tmp_path / "p")
    out = export_filtered(store, tmp_path / "rows.parquet", fmt="parquet")
    back = pd.read_parquet(out.path)
    expected = _merged(store)
    assert out.fmt == "parquet" and len(back) == out.n_rows == len(expected)
    pd.testing.assert_series_equal(
        back[VOL].reset_index(drop=True), expected[VOL].reset_index(drop=True), check_names=False
    )


@pytest.mark.unit
def test_export_relation_refuses_unknown_columns_and_formats(tmp_path):
    store = _plate(tmp_path / "p")
    rel = store.run_filtered(None)
    with pytest.raises(ValueError, match="Unknown export column"):
        export_relation(rel, tmp_path / "x.csv", columns=['object_id"; DROP TABLE merged; --'])
    with pytest.raises(ValueError, match="No columns"):
        export_relation(rel, tmp_path / "x.csv", columns=[])
    with pytest.raises(ValueError):
        export_relation(rel, tmp_path / "x.xlsx", fmt="xlsx")


@pytest.mark.unit
def test_summary_group_columns_prefers_the_well_then_the_scene():
    assert summary_group_columns(["scene_key", VOL]) == ["scene_key"]
    assert summary_group_columns(["scene_key", "Metadata_Well"]) == ["Metadata_Well"]
    assert summary_group_columns(["scene_key", "metadata_plate", "Metadata_Well"]) == [
        "metadata_plate",
        "Metadata_Well",
    ]
    cols = ["dataset_id", "scene_key"]
    assert summary_group_columns(cols, multi_dataset=True) == ["dataset_id", "scene_key"]
    assert summary_group_columns(cols) == ["scene_key"]


@pytest.mark.unit
def test_summarize_groups_matches_pandas_per_scene(tmp_path):
    store = _plate(tmp_path / "p", n_scenes=12, per_scene=50)
    rel = store.run_filtered(None)
    stats = ("count", "median", "mean", "std", "min", "max", "q25", "q75")
    got = summarize_groups(rel, ["scene_key"], [VOL, FEAT], stats)
    # Natural order: S2 before S10.
    assert list(got["scene_key"]) == [f"S{i}" for i in range(12)]
    merged = _merged(store)
    grouped = merged.groupby("scene_key")
    expected = {
        "n_objects": grouped.size(),
        f"{VOL}_count": grouped[VOL].count(),
        f"{VOL}_median": grouped[VOL].median(),
        f"{VOL}_mean": grouped[VOL].mean(),
        f"{VOL}_std": grouped[VOL].std(),
        f"{VOL}_min": grouped[VOL].min(),
        f"{VOL}_max": grouped[VOL].max(),
        f"{VOL}_q25": grouped[VOL].quantile(0.25),
        f"{VOL}_q75": grouped[VOL].quantile(0.75),
        f"{FEAT}_median": grouped[FEAT].median(),
    }
    indexed = got.set_index("scene_key")
    for column, values in expected.items():
        np.testing.assert_allclose(
            indexed[column].to_numpy(float), values.loc[indexed.index].to_numpy(float), rtol=1e-9
        )


@pytest.mark.unit
def test_summarize_groups_by_well_counts_sites_and_chunks_wide_selects(tmp_path, monkeypatch):
    from bfs2.analytics import table_export

    store = _plate(tmp_path / "p", n_scenes=8, per_scene=20, wells=True)
    rel = store.run_filtered(FilterSpec(classes=("interphase",)))
    features = [VOL, FEAT]
    got = summarize_groups(rel, ["Metadata_Well"], features)
    assert list(got["Metadata_Well"]) == ["B01", "B02", "B03", "B04"]
    assert list(got["n_scenes"]) == [2, 2, 2, 2]
    merged = _merged(store, FilterSpec(classes=("interphase",)))
    assert list(got["n_objects"]) == list(merged.groupby("Metadata_Well").size())
    assert len(got.columns) == 3 + 5 * len(features)
    # More terms than one SELECT may hold (DuckDB's stack on Windows) come back as the same table.
    monkeypatch.setattr(table_export, "_MAX_EXPRS_PER_SELECT", 3)
    pd.testing.assert_frame_equal(summarize_groups(rel, ["Metadata_Well"], features), got)


@pytest.mark.unit
def test_summarize_groups_without_keys_is_one_row_and_rejects_unknown_columns(tmp_path):
    store = _plate(tmp_path / "p")
    rel = store.run_filtered(None)
    one = summarize_groups(rel, [], [VOL], ("median",))
    assert len(one) == 1 and int(one["n_objects"].iloc[0]) == len(_merged(store))
    with pytest.raises(ValueError, match="Unknown summary column"):
        summarize_groups(rel, ["no_such_column"], [VOL])
    with pytest.raises(ValueError):
        summarize_groups(rel, ["scene_key"], [VOL], ("mode",))


@pytest.mark.unit
def test_class_fractions_table_sums_to_one_per_group_and_matches_pandas(tmp_path):
    store = _plate(tmp_path / "p", n_scenes=10, per_scene=60)
    got = class_fractions_table(store.run_filtered(None), ["scene_key"], "predicted_class")
    assert list(got["scene_key"]) == [f"S{i}" for i in range(10)]
    fraction_cols = [f"{c}_fraction" for c in sorted(CLASSES)]
    np.testing.assert_allclose(got[fraction_cols].sum(axis=1), 1.0, rtol=1e-12)
    merged = _merged(store).dropna(subset=["predicted_class"])
    counts = merged.groupby(["scene_key", "predicted_class"]).size().unstack(fill_value=0)
    indexed = got.set_index("scene_key")
    for cls in CLASSES:
        assert list(indexed[f"{cls}_n"]) == list(counts.reindex(indexed.index)[cls])
    assert list(indexed["n_classified"]) == list(counts.reindex(indexed.index).sum(axis=1))


@pytest.mark.unit
def test_class_fractions_table_pooled_and_without_a_classifier(tmp_path):
    store = _plate(tmp_path / "p")
    pooled = class_fractions_table(store.run_filtered(None), [], "predicted_class")
    assert len(pooled) == 1 and pooled[[f"{c}_fraction" for c in CLASSES]].sum(axis=1).iloc[0] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="classifier"):
        class_fractions_table(store.run_filtered(None), ["scene_key"], "class__missing")


@pytest.mark.unit
def test_write_frame_writes_lf_csv_and_parquet(tmp_path):
    frame = pd.DataFrame({"scene_key": ["S0", "S1"], "n_objects": [3, 4]})
    csv = write_frame(frame, tmp_path / "s.csv")
    assert csv.n_rows == 2 and csv.n_cols == 2 and b"\r\n" not in csv.path.read_bytes()
    parquet = write_frame(frame, tmp_path / "s.parquet", "parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(parquet.path), frame)


@pytest.mark.unit
def test_exports_write_their_own_temp_file_and_leave_another_writers_alone(tmp_path):
    """Two exports to one name (two viewers, one second) must not share, truncate or rename each other's temp file."""
    store = _plate(tmp_path / "p")
    frame = pd.DataFrame({"scene_key": ["S0", "S1"], "n_objects": [3, 4]})
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    for name, export in (
        ("rows.csv", lambda target: export_filtered(store, target)),
        ("rows.parquet", lambda target: export_filtered(store, target, fmt="parquet")),
        ("summary.csv", lambda target: write_frame(frame, target)),
        ("summary.parquet", lambda target: write_frame(frame, target, "parquet")),
    ):
        target = out_dir / name
        # Another export of the same name, still writing its rows.
        other = target.with_name(f"{target.name}.partial")
        other.write_text("another export's unfinished rows\n", encoding="utf-8")
        out = export(target)
        assert other.read_text(encoding="utf-8") == "another export's unfinished rows\n", name
        assert out.path == target and target.read_bytes() != other.read_bytes()
        assert sorted(p.name for p in out_dir.iterdir() if p.name.startswith(f"{name}.")) == [other.name], name


@pytest.mark.unit
def test_a_failed_export_removes_only_its_own_temp_file(tmp_path, monkeypatch):
    from bfs2.analytics import table_export

    def refuse(_tmp: Path, _path: Path) -> None:
        raise PermissionError("the target is open in Excel")

    monkeypatch.setattr(table_export, "_replace_into", refuse)
    store = _plate(tmp_path / "p")
    for name, export in (
        ("rows.csv", lambda target: export_filtered(store, target)),
        ("summary.csv", lambda target: write_frame(pd.DataFrame({"n": [1]}), target)),
    ):
        target = tmp_path / name
        other = target.with_name(f"{target.name}.partial")
        other.write_text("another export's unfinished rows\n", encoding="utf-8")
        with pytest.raises(PermissionError, match="Excel"):
            export(target)
        assert other.read_text(encoding="utf-8") == "another export's unfinished rows\n", name
        assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(f"{name}.")) == [other.name], name
        assert not target.exists()


@pytest.mark.unit
def test_download_guard_and_byte_formatting():
    assert download_allowed(EXPORT_DOWNLOAD_MAX_BYTES)
    assert not download_allowed(EXPORT_DOWNLOAD_MAX_BYTES + 1)
    assert download_allowed(10, limit=10) and not download_allowed(11, limit=10)
    assert EXPORT_DOWNLOAD_MAX_BYTES == 200 * 1024 * 1024
    assert format_bytes(812) == "812 B"
    assert format_bytes(4300) == "4.2 KiB"
    assert format_bytes(312 * 1024**2) == "312.0 MiB"
    assert format_bytes(3 * 1024**3) == "3.0 GiB"
