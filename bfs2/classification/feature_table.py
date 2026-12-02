"""Feature tables read in row blocks, with the values and dtypes of a whole-table read.

Classification used to ``pd.read_csv`` / ``pd.read_parquet`` the whole features
table. :class:`FeatureTable` reads the same table one block of rows at a time
and guarantees that concatenating the blocks gives exactly the DataFrame the
whole-table read gives (values, dtypes, row order), so code that works block by
block computes what the in-memory code computed.

Layouts:

* a CSV file (anything that is not Parquet, as the callers decided before);
* a Parquet file, or a directory of Parquet files (flat, e.g. the
  ``chunk_NNNNNN.parquet`` files ``ParquetDatasetWriter`` writes, or
  hive-partitioned ``scene_id=.../timepoint=...``), read in the order and with
  the partition columns ``pd.read_parquet(directory)`` uses.

Two whole-table effects a block does not see on its own are reapplied:

* **dtype unification.** An integer column with a null anywhere is float64 in
  the whole read even in blocks with no null; a CSV column that holds one
  unparseable token anywhere is object (pandas 2) or str (pandas 3) in the whole
  read. :meth:`FeatureTable.dtypes` is the whole-read dtype per column and every
  block is cast to it.
* **CSV internal chunking.** pandas parses a CSV in internal chunks of
  ``buffer_lines`` rows (from the table width), each with its own dtypes -- a
  column's text is kept as text only in chunks that contain a bad token, an
  int chunk stays int inside an object column. A block is exactly one such
  chunk, so every cell comes out as the whole read gives it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PARQUET_SUFFIXES = (".parquet", ".pq")

# Target cells per block: ~16M cells is ~128 MB of float64.
_TARGET_BLOCK_CELLS = 1 << 24
# Parquet row blocks pyarrow may decode ahead of the one being processed.
_READAHEAD_BLOCKS = 2


def _csv_buffer_lines(table_width: int) -> int:
    """Rows per internal chunk of pandas' C parser (``TextReader.buffer_lines``)."""
    heuristic = 2**20 // max(1, table_width)
    lines = 1
    while lines * 2 < heuristic:
        lines *= 2
    return lines


def _common_dtype(dtypes: Sequence[Any]) -> Any:
    """The dtype pandas gives a column whose internal chunks parsed to ``dtypes``."""
    from pandas.core.dtypes.cast import find_common_type

    unique = list(dict.fromkeys(dtypes))
    if len(unique) == 1:
        return unique[0]
    return find_common_type(unique)


def _cast_like(series: pd.Series, dtype: Any) -> pd.Series:
    if series.dtype == dtype:
        return series
    return series.astype(dtype)


class FeatureTable:
    """A features table on disk, read in row blocks."""

    def __init__(self, path: Path, file_format: str):
        self.path = path
        self.format = file_format
        self._columns: list[str] | None = None
        self._dtypes: dict[str, Any] | None = None
        self._num_rows: int | None = None
        self._dataset: Any = None
        self._categories: dict[str, list[Any]] = {}

    @classmethod
    def open(cls, path: str | Path) -> FeatureTable:
        """Open a CSV file, a Parquet file or a directory of Parquet files."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Features table not found: {path}")
        if path.is_dir() or path.suffix.lower() in PARQUET_SUFFIXES:
            table = cls(path, "parquet")
            table._open_parquet()
        else:
            table = cls(path, "csv")
            table._columns = list(pd.read_csv(path, nrows=0).columns)
        return table

    def __repr__(self) -> str:
        return f"FeatureTable({str(self.path)!r}, format={self.format!r})"

    # --- metadata -------------------------------------------------------------

    @property
    def columns(self) -> list[str]:
        assert self._columns is not None
        return list(self._columns)

    @property
    def num_rows(self) -> int:
        if self._num_rows is None:
            self._profile()
        assert self._num_rows is not None
        return self._num_rows

    def dtypes(self) -> dict[str, Any]:
        """Whole-table pandas dtype of every column (one pass over a CSV the first time)."""
        if self._dtypes is None:
            self._profile()
        assert self._dtypes is not None
        return dict(self._dtypes)

    # --- reading --------------------------------------------------------------

    def block_rows(self, n_columns: int | None = None) -> int:
        """Rows per block for reading ``n_columns`` columns.

        A CSV block is exactly one of pandas' internal parser chunks: a block
        spanning two would merge their dtypes (an int chunk and a float chunk
        become float) before the whole-table cast, where the whole read keeps
        each chunk's own values (``0`` stays an int in an object column).
        """
        width = len(self.columns)
        if self.format == "csv":
            return _csv_buffer_lines(width)
        return max(1024, _TARGET_BLOCK_CELLS // max(1, n_columns or width))

    def iter_frames(
        self, columns: Sequence[str] | None = None, block_rows: int | None = None
    ) -> Iterator[pd.DataFrame]:
        """Yield the table in row order, block by block, cast to the whole-table dtypes.

        ``columns`` selects (and orders) the columns; every name must exist.
        Each block has a fresh RangeIndex; the row position in the table is
        the running sum of the block lengths.
        """
        wanted = self.columns if columns is None else list(columns)
        missing = [c for c in wanted if c not in set(self.columns)]
        if missing:
            raise KeyError(f"{self.path.name} has no column(s) {missing}; it has {self.columns[:12]}...")
        dtypes = self.dtypes()
        for frame in self._raw_frames(wanted, block_rows):
            for column in wanted:
                frame[column] = self._harmonize(column, frame[column], dtypes[column])
            yield frame

    def read(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """The whole table (or ``columns`` of it) in memory, as the old whole-table read gave it."""
        frames = list(self.iter_frames(columns))
        if not frames:
            wanted = self.columns if columns is None else list(columns)
            return pd.DataFrame({c: pd.Series(dtype=self.dtypes()[c]) for c in wanted})
        return pd.concat(frames, ignore_index=True)

    # --- internals ------------------------------------------------------------

    def _open_parquet(self) -> None:
        import pyarrow.dataset as ds

        # pd.read_parquet -> pyarrow.parquet.read_table discovers directories
        # with hive partitioning and dictionary-typed partition keys; the same
        # discovery gives the same partition columns, categories and file order.
        partitioning = ds.HivePartitioning.discover(infer_dictionary=True) if self.path.is_dir() else None
        self._dataset = ds.dataset(str(self.path), format="parquet", partitioning=partitioning)
        # A pandas index stored as a column (__index_level_0__ from
        # df.to_parquet with a non-default index) is the index of the whole
        # read, not a column of it.
        pandas_metadata = self._dataset.schema.pandas_metadata or {}
        index_columns = {name for name in pandas_metadata.get("index_columns", []) if isinstance(name, str)}
        self._columns = [name for name in self._dataset.schema.names if name not in index_columns]

    def _raw_frames(self, columns: list[str], block_rows: int | None) -> Iterator[pd.DataFrame]:
        if self.format == "csv":
            rows = block_rows or self.block_rows(len(columns))
            lines = _csv_buffer_lines(len(self.columns))
            if rows != lines:
                raise ValueError(f"CSV blocks must be {lines} rows (one pandas parser chunk); got {rows}")
            usecols = columns
            with pd.read_csv(self.path, usecols=usecols, chunksize=rows) as reader:
                for frame in reader:
                    yield frame.loc[:, columns].reset_index(drop=True)
            return
        rows = block_rows or self.block_rows(len(columns))
        # pyarrow reads ahead 16 batches and 4 files by default, which holds
        # tens of blocks in memory at once; two blocks keep the reader busy.
        batches = self._dataset.to_batches(
            columns=columns, batch_size=rows, batch_readahead=_READAHEAD_BLOCKS, fragment_readahead=1
        )
        for batch in batches:
            if batch.num_rows:
                yield batch.to_pandas().reset_index(drop=True)

    def _harmonize(self, column: str, series: pd.Series, dtype: Any) -> pd.Series:
        if isinstance(dtype, pd.CategoricalDtype):
            if series.dtype == dtype:
                return series
            return pd.Series(pd.Categorical(series, dtype=dtype), name=series.name)
        return _cast_like(series, dtype)

    def _profile(self) -> None:
        """Whole-table dtypes and row count."""
        if self.format == "csv":
            self._profile_csv()
        else:
            self._profile_parquet()

    def _profile_csv(self) -> None:
        seen: dict[str, list[Any]] = {c: [] for c in self.columns}
        n_rows = 0
        rows = self.block_rows(len(self.columns))
        with pd.read_csv(self.path, chunksize=rows) as reader:
            for frame in reader:
                n_rows += len(frame)
                for column in self.columns:
                    seen[column].append(frame[column].dtype)
        if n_rows == 0:
            empty = pd.read_csv(self.path)
            self._dtypes = dict(empty.dtypes.items())
        else:
            self._dtypes = {c: _common_dtype(d) for c, d in seen.items()}
        self._num_rows = n_rows

    def _profile_parquet(self) -> None:
        import pyarrow as pa

        schema = self._dataset.schema
        file_columns = self._file_columns()
        empty = schema.empty_table().to_pandas()
        dtypes: dict[str, Any] = dict(empty.dtypes.items())
        nullable_ints = [
            f.name
            for f in schema
            if (pa.types.is_integer(f.type) or pa.types.is_boolean(f.type)) and f.name in file_columns
        ]
        with_nulls = self._columns_with_nulls(nullable_ints)
        for name in with_nulls:
            # Only plain numpy int/bool columns change dtype when a null shows
            # up; a pandas nullable dtype (Int64, boolean) from the stored
            # pandas metadata holds the null as it is.
            if isinstance(dtypes[name], np.dtype) and dtypes[name].kind in "iub":
                field = schema.field(name)
                dtypes[name] = np.dtype(object) if pa.types.is_boolean(field.type) else np.dtype(np.float64)
        dictionary_columns = [f.name for f in schema if pa.types.is_dictionary(f.type) and f.name in file_columns]
        for name in dictionary_columns:
            dtypes[name] = self._unified_categories(name, empty[name].dtype)
        partitioning = getattr(self._dataset, "partitioning", None)
        if partitioning is not None:
            # Hive keys carry the whole dictionary in every block already; their
            # dtype is that dictionary's, which an empty schema table cannot give.
            for field, dictionary in zip(partitioning.schema, partitioning.dictionaries or [], strict=False):
                if dictionary is not None:
                    keys = pa.DictionaryArray.from_arrays(pa.array([], type=pa.int32()), dictionary)
                    dtypes[field.name] = keys.to_pandas().dtype
        self._dtypes = dtypes
        self._num_rows = int(self._dataset.count_rows())

    def _file_columns(self) -> set[str]:
        """Columns stored in the files (not hive partition keys)."""
        import pyarrow.dataset as ds

        keys: set[str] = set()
        for fragment in self._dataset.get_fragments():
            keys.update(ds.get_partition_keys(fragment.partition_expression))
        return {name for name in self._dataset.schema.names if name not in keys}

    def _columns_with_nulls(self, names: list[str]) -> set[str]:
        """Which of ``names`` hold a null anywhere (row-group statistics, else a scan)."""
        if not names:
            return set()
        import pyarrow.parquet as pq

        found: set[str] = set()
        unknown: set[str] = set()
        for fragment in self._dataset.get_fragments():
            metadata = pq.ParquetFile(fragment.path).metadata
            positions = {metadata.schema.column(i).name: i for i in range(metadata.num_columns)}
            for name in names:
                if name in found or name in unknown:
                    continue
                index = positions.get(name)
                if index is None:  # column absent from this file: the whole read fills nulls
                    found.add(name)
                    continue
                for row_group in range(metadata.num_row_groups):
                    stats = metadata.row_group(row_group).column(index).statistics
                    if stats is None or not stats.has_null_count:
                        unknown.add(name)
                        break
                    if stats.null_count:
                        found.add(name)
                        break
        for name in sorted(unknown - found):
            for batch in self._dataset.to_batches(columns=[name]):
                if batch.column(0).null_count:
                    found.add(name)
                    break
        return found

    def _unified_categories(self, name: str, base: Any) -> pd.CategoricalDtype:
        """Categories of a dictionary column across all blocks, in first-seen order (pyarrow's unify)."""
        categories: dict[Any, None] = {}
        ordered = bool(getattr(base, "ordered", False))
        for batch in self._dataset.to_batches(columns=[name]):
            for value in batch.column(0).dictionary.to_pylist():
                categories.setdefault(value, None)
        return pd.CategoricalDtype(categories=list(categories), ordered=ordered)
