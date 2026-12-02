"""FeatureTable blocks must concatenate to exactly the whole-table read.

The reference is what classification has always done: ``pd.read_csv(path)`` or
``pd.read_parquet(path)`` on the whole file. ``assert_frame_equal`` with
``check_exact`` compares values, dtypes, column order and row order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bfs2.classification.feature_table import FeatureTable, _csv_buffer_lines

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

pytestmark = pytest.mark.unit


def _wide_poisoned_csv(path, n_rows=3000, width=4096, seed=0):
    """A table wide enough that pandas parses it in many 128-row internal chunks.

    ``labels`` is text in most internal chunks but purely numeric in one of
    them, so its cells are str in some chunks and float in another -- the
    whole-read representation that only aligned blocks reproduce. ``poisoned``
    is numeric with one Windows ``1.#INF`` token.
    """
    rng = np.random.default_rng(seed)
    data = {
        "scene_id": [f"S{i % 3}" for i in range(n_rows)],
        "timepoint": rng.integers(0, 5, n_rows),
        "object_id": np.arange(n_rows),
        "ints_with_gaps": rng.integers(0, 100, n_rows).astype(float),
    }
    lines = _csv_buffer_lines(width)
    labels = np.array([f"{i},{i + 1}" for i in range(n_rows)], dtype=object)
    labels[lines * 2 : lines * 3] = [str(i) for i in range(lines)]
    data["labels"] = labels
    # Object overall (one text cell near the end), int in chunk 0, float in
    # chunk 1 (one blank): the whole read keeps chunk 0's values as ints,
    # which a block spanning chunks 0 and 1 would have turned into floats.
    mixed = np.arange(n_rows).astype(object)
    mixed[lines + 5] = None
    mixed[n_rows - 10] = "oops"
    data["mixed"] = mixed
    poisoned = rng.standard_normal(n_rows).astype(object)
    poisoned[lines * 5 + 3] = "1.#INF"
    data["poisoned"] = poisoned
    for k in range(width - len(data)):
        data[f"f{k}"] = rng.standard_normal(n_rows) if k < 8 else 0
    frame = pd.DataFrame(data)
    frame.loc[7, "ints_with_gaps"] = np.nan
    frame.to_csv(path, index=False)
    return lines


def test_csv_blocks_equal_whole_read_with_poisoned_and_text_columns(tmp_path):
    path = tmp_path / "wide.csv"
    lines = _wide_poisoned_csv(path)
    whole = pd.read_csv(path)
    table = FeatureTable.open(path)
    assert table.num_rows == len(whole)
    pd.testing.assert_frame_equal(pd.concat(table.iter_frames(), ignore_index=True), whole)
    for column in ("labels", "mixed"):
        types = pd.concat(table.iter_frames([column]), ignore_index=True)[column].map(type)
        pd.testing.assert_series_equal(types, whole[column].map(type))
    assert whole["mixed"].map(type).iloc[0] is int, "the fixture must keep ints in the object column"
    # Why a block is one parser chunk: a two-chunk block merges chunk 0's ints
    # with chunk 1's floats before the whole-table cast could see them.
    assert table.block_rows() == lines
    two_chunks = next(pd.read_csv(path, usecols=["mixed"], chunksize=2 * lines))["mixed"]
    assert two_chunks.map(type).iloc[0] is float

    subset = ["object_id", "poisoned", "f3"]
    pd.testing.assert_frame_equal(table.read(subset), whole[subset])


def test_csv_blocks_must_align_with_pandas_internal_chunks(tmp_path):
    path = tmp_path / "wide.csv"
    lines = _wide_poisoned_csv(path, n_rows=700)
    for wrong in (lines + 1, lines * 2):
        with pytest.raises(ValueError, match="one pandas parser chunk"):
            next(FeatureTable.open(path).iter_frames(block_rows=wrong))


def _frame(rng, n, scene):
    frame = pd.DataFrame(
        {
            "scene_id": scene,
            "timepoint": rng.integers(0, 4, n),
            "object_id": np.arange(n),
            "f32": rng.standard_normal(n).astype(np.float32),
            "f64": rng.standard_normal(n),
            "count": rng.integers(0, 50, n),
        }
    )
    return frame


def test_parquet_file_and_flat_directory_equal_whole_read(tmp_path):
    rng = np.random.default_rng(1)
    flat = tmp_path / "flat"
    flat.mkdir()
    for k in range(6):
        frame = _frame(rng, int(rng.integers(3, 40)), f"S{k % 2}")
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if k == 4:  # a null in an int column turns the whole column float64
            table = table.set_column(5, "count", pa.array([None] + frame["count"].tolist()[1:], type=pa.int64()))
        pq.write_table(table, flat / f"chunk_{k:06d}.parquet", row_group_size=5)
    (flat / "_manifest.json").write_text("{}")
    single = tmp_path / "one.parquet"
    pq.write_table(pa.Table.from_pandas(_frame(rng, 100, "S0"), preserve_index=False), single, row_group_size=7)
    for path in (flat, single):
        whole = pd.read_parquet(path)
        table = FeatureTable.open(path)
        assert table.num_rows == len(whole)
        pd.testing.assert_frame_equal(pd.concat(table.iter_frames(block_rows=4), ignore_index=True), whole)
    assert FeatureTable.open(flat).dtypes()["count"] == np.float64


def test_parquet_hive_directory_equal_whole_read(tmp_path):
    rng = np.random.default_rng(2)
    for scene in ("S0", "S1", "S10"):
        for timepoint in (1, 2, 10):
            folder = tmp_path / "hive" / f"scene_id={scene}" / f"timepoint={timepoint}"
            folder.mkdir(parents=True)
            frame = _frame(rng, int(rng.integers(3, 30)), scene).drop(columns=["scene_id", "timepoint"])
            pq.write_table(
                pa.Table.from_pandas(frame, preserve_index=False), folder / "part-0.parquet", row_group_size=4
            )
    whole = pd.read_parquet(tmp_path / "hive")
    table = FeatureTable.open(tmp_path / "hive")
    pd.testing.assert_frame_equal(pd.concat(table.iter_frames(block_rows=3), ignore_index=True), whole)
    pd.testing.assert_frame_equal(table.read(["timepoint", "f64"]), whole[["timepoint", "f64"]])


def test_parquet_categorical_column_gets_unified_categories(tmp_path):
    folder = tmp_path / "cats"
    folder.mkdir()
    for k, values in enumerate((["a", "b"], ["c", "a"], ["d"])):
        frame = pd.DataFrame({"kind": pd.Categorical(values), "x": np.arange(len(values), dtype=float)})
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), folder / f"chunk_{k}.parquet")
    whole = pd.read_parquet(folder)
    pd.testing.assert_frame_equal(FeatureTable.open(folder).read(), whole)


def test_open_reports_missing_path_and_columns(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        FeatureTable.open(tmp_path / "nope.csv")
    path = tmp_path / "t.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(path, index=False)
    with pytest.raises(KeyError, match="no column"):
        next(FeatureTable.open(path).iter_frames(["b"]))


def test_empty_csv_reads_as_the_whole_read(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("a,b\n")
    table = FeatureTable.open(path)
    assert table.num_rows == 0
    pd.testing.assert_frame_equal(table.read(), pd.read_csv(path))


def test_parquet_with_a_stored_pandas_index_reads_its_columns(tmp_path):
    """df.to_parquet keeps a non-default index as __index_level_0__; it is not a feature column."""
    frame = pd.DataFrame({"object_id": np.arange(10), "area": np.arange(10.0)}).iloc[[1, 2, 5, 7]]
    path = tmp_path / "indexed.parquet"
    frame.to_parquet(path)
    table = FeatureTable.open(path)
    assert table.columns == ["object_id", "area"]
    pd.testing.assert_frame_equal(table.read(), pd.read_parquet(path).reset_index(drop=True))
    from bfs2.classification.feature_loader import StreamingFeatureLoader

    assert StreamingFeatureLoader(path).feature_columns == ["area"]


def test_parquet_nullable_pandas_dtypes_keep_their_dtype(tmp_path):
    frame = pd.DataFrame(
        {
            "object_id": pd.array([1, None, 3, 4], dtype="Int64"),
            "flag": pd.array([True, None, False, True], dtype="boolean"),
            "plain": [1, 2, 3, 4],
        }
    )
    path = tmp_path / "nullable.parquet"
    frame.to_parquet(path, index=False, row_group_size=2)
    pd.testing.assert_frame_equal(FeatureTable.open(path).read(), pd.read_parquet(path))
