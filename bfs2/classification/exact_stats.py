"""Exact statistics over feature tables read in row blocks.

Classification fits its scalers and its per-plate medians over the whole
feature table, which in memory means the whole table at once. The functions
here compute the same numbers from the table read one block of rows at a time,
and they are not approximations: every result is bit-for-bit the value the
in-memory numpy / scikit-learn call produces. Each one names the computation it
reproduces.

numpy is used directly (not ``get_array_module()``): the whole point is to
reproduce numpy's own CPU arithmetic, including the order in which it adds
numbers up.

Two numpy facts carry most of the weight, and both are pinned by tests:

* ``np.sum`` over a contiguous float64 column is a *pairwise* sum whose tree is
  fixed by the column length alone (``_pairwise_split``). A column of ``n``
  rows can therefore be summed block by block, as long as the blocks are whole
  subtrees of that tree and the subtree sums are added back together in the
  same tree shape.
* A sum that has to cast (float32 data into a float64 accumulator) goes through
  numpy's 8192-element iterator buffer: each buffer is summed pairwise and the
  buffers are added in order. Blocks aligned to 8192 rows reproduce it.

Order statistics (medians, quantiles) are found by radix selection over an
order-preserving integer key: each pass over the data histograms one more digit
of the keys in the bucket that holds the wanted rank, so memory is bounded by
the histogram, not the table. The value found is the k-th smallest exactly; the
combination into a median or a quantile then repeats numpy's arithmetic. The
one thing selection cannot pin down is *which* zero numpy's partition leaves at
a rank when a column holds both ``-0.0`` and ``+0.0``; every combination below
either erases the sign (a median adds numpy's ``0.0`` identity) or turns a zero
spread into 1.0, so no output depends on it.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np

# numpy's pairwise summation (loops_utils.h.src): below 8 elements a plain loop,
# up to PW_BLOCKSIZE an 8-accumulator loop, above that the array is halved at a
# multiple of 8 and the halves are summed recursively.
_PW_BLOCKSIZE = 128
# numpy's iterator buffer size (NPY_BUFSIZE): a casting reduction sums each
# buffer pairwise and adds the buffers up in order.
_NPY_BUFSIZE = 8192
# Below this many rows np.nanmedian uses its masked-array path (_nanmedian_small).
_NANMEDIAN_SMALL_ROWS = 600

# Radix selection: a bucket this small is collected and partitioned directly
# instead of being histogrammed digit by digit, as long as all buckets
# collected in one pass stay within _COLLECT_BUDGET keys.
_COLLECT_MAX = 1 << 16
_COLLECT_BUDGET = 1 << 25
_HIST_BUDGET_BYTES = 256 << 20

ArrayBlocks = Callable[[], Iterable[np.ndarray]]


def _pairwise_split(m: int) -> int:
    """Where numpy's pairwise sum splits an ``m``-element run (m > PW_BLOCKSIZE)."""
    half = m // 2
    return half - half % 8


_COMBINE = -1


def pairwise_ops(n_rows: int, max_rows: int) -> Iterator[int]:
    """numpy's pairwise-sum tree over ``n_rows`` rows, cut at subtrees of at most ``max_rows``, in post-order.

    Yields a subtree's size (sum those rows with ``np.sum``) or ``_COMBINE``
    (add the last two sums). Folding the sums in this order reproduces
    ``np.sum`` of all ``n_rows`` at once, holding only O(log n) partial sums.
    """
    if max_rows < _PW_BLOCKSIZE:
        raise ValueError(f"max_rows must be at least {_PW_BLOCKSIZE} (numpy's pairwise leaf size), got {max_rows}")
    stack: list[tuple[int, bool]] = [(n_rows, False)]
    while stack:
        m, expanded = stack.pop()
        if expanded:
            yield _COMBINE
        elif m <= max_rows:
            yield m
        else:
            left = _pairwise_split(m)
            stack.extend([(m, True), (m - left, False), (left, False)])


def pairwise_leaves(n_rows: int, max_rows: int) -> Iterator[int]:
    """The subtree sizes of :func:`pairwise_ops`, in row order."""
    return (op for op in pairwise_ops(n_rows, max_rows) if op != _COMBINE)


def _rechunk(blocks: Iterable[np.ndarray], sizes: Iterable[int], n_cols: int) -> Iterator[np.ndarray]:
    """Re-cut a stream of row blocks into F-ordered blocks of exactly ``sizes`` rows."""
    pending: list[np.ndarray] = []
    pending_rows = 0
    source = iter(blocks)
    for size in sizes:
        while pending_rows < size:
            try:
                block = next(source)
            except StopIteration:
                raise ValueError(
                    f"The row stream ended {size - pending_rows} row(s) early; the table reported more rows than it "
                    "yielded. Re-open the table: it changed while it was being read."
                ) from None
            if len(block):
                pending.append(block)
                pending_rows += len(block)
        dtype = np.result_type(*[p.dtype for p in pending]) if pending else np.dtype(np.float64)
        out = np.empty((size, n_cols), dtype=dtype, order="F")
        filled = 0
        while filled < size:
            head = pending[0]
            take = min(len(head), size - filled)
            out[filled : filled + take] = head[:take]
            filled += take
            if take == len(head):
                pending.pop(0)
            else:
                pending[0] = head[take:]
        pending_rows -= size
        yield out
    for block in source:
        if len(block):
            raise ValueError("The row stream yielded more rows than the table reported. Re-open the table.")


class _ColumnSum:
    """``np.sum(X, axis=0)`` of an F-ordered ``X`` (float64 result), fed block by block.

    ``casting=True`` reproduces a float32 ``X`` summed into a float64
    accumulator (8192-row buffers added in order); otherwise numpy's pairwise
    tree, folded as each subtree completes so only O(log n) sums are held.
    """

    def __init__(self, n_rows: int, n_cols: int, casting: bool, max_rows: int):
        self.n_rows = n_rows
        self.casting = casting
        self.max_rows = max_rows
        self._running = np.zeros(n_cols, dtype=np.float64)
        self._stack: list[np.ndarray] = []
        self._ops = pairwise_ops(n_rows, max_rows) if not casting else iter(())
        self._lookahead = next(self._ops, None)

    def segment_sizes(self) -> Iterator[int]:
        if self.casting:
            full, rest = divmod(self.n_rows, _NPY_BUFSIZE)
            return itertools.chain(itertools.repeat(_NPY_BUFSIZE, full), [rest] if rest or not full else [])
        return pairwise_leaves(self.n_rows, self.max_rows)

    def add(self, segment_sum: np.ndarray) -> None:
        if self.casting:
            self._running = self._running + segment_sum
            return
        if self._lookahead is None or self._lookahead == _COMBINE:
            raise ValueError("More segment sums than the pairwise tree has leaves.")
        self._stack.append(segment_sum)
        self._lookahead = next(self._ops, None)
        while self._lookahead == _COMBINE:
            right = self._stack.pop()
            left = self._stack.pop()
            self._stack.append(left + right)
            self._lookahead = next(self._ops, None)

    def total(self) -> np.ndarray:
        if self.casting:
            return self._running
        if self._lookahead is not None or len(self._stack) != 1:
            raise ValueError("The pairwise tree is not complete: some segments were never added.")
        return self._stack[0]


class RunningSum:
    """``np.sum`` of a 1-D array of ``n_rows`` values in its own dtype, fed in pieces.

    What pandas' ``Series.mean`` sums (``nanops.nanmean``: ``values.sum()`` in
    the values' float dtype, divided by the count): ``mean()`` returns that.
    """

    def __init__(self, n_rows: int, dtype=np.float64, max_rows: int = 1 << 20):
        self.n_rows = n_rows
        self.dtype = np.dtype(dtype)
        self._sum = _ColumnSum(n_rows, 1, False, max_rows)
        self._sizes = iter(self._sum.segment_sizes())
        self._need = next(self._sizes, None)
        self._pending: list[np.ndarray] = []
        self._pending_rows = 0
        self._fed = 0

    def add(self, values: np.ndarray) -> None:
        values = np.asarray(values)
        if values.dtype != self.dtype:
            raise ValueError(f"RunningSum sums {self.dtype} values; got {values.dtype}")
        self._fed += len(values)
        if self._fed > self.n_rows:
            raise ValueError(f"RunningSum was sized for {self.n_rows} values and got {self._fed}")
        self._pending.append(values)
        self._pending_rows += len(values)
        while self._need is not None and self._pending_rows >= self._need:
            joined = np.concatenate(self._pending) if len(self._pending) > 1 else self._pending[0]
            self._sum.add(np.atleast_1d(np.sum(joined[: self._need])))
            rest = joined[self._need :]
            self._pending = [rest] if len(rest) else []
            self._pending_rows = len(rest)
            self._need = next(self._sizes, None)

    def total(self):
        if self._fed != self.n_rows:
            raise ValueError(f"RunningSum was sized for {self.n_rows} values and got {self._fed}")
        if self._need == 0:  # an empty array has one empty segment
            self._sum.add(np.atleast_1d(np.sum(np.empty(0, dtype=self.dtype))))
            self._need = None
        return self.dtype.type(0) + self._sum.total()[0]

    def mean(self):
        """``pd.Series(values).mean()`` of everything fed (NaN-free values)."""
        count = self.dtype.type(self.n_rows)
        return self.total() / count if self.n_rows > 0 else self.dtype.type(np.nan)


def _block_rows_for(n_cols: int, budget_bytes: int = 64 << 20) -> int:
    rows = budget_bytes // max(1, 8 * n_cols)
    return max(_PW_BLOCKSIZE, rows)


def _validated(block: np.ndarray, estimator) -> np.ndarray:
    """``validate_data``'s conversion and finiteness check, applied to one block."""
    from sklearn.utils import check_array
    from sklearn.utils.validation import FLOAT_DTYPES

    return check_array(block, dtype=FLOAT_DTYPES, ensure_all_finite="allow-nan", estimator=estimator, input_name="X")


def _check_shape(n_rows: int, n_cols: int, estimator) -> None:
    """Raise the error ``validate_data`` raises for an empty X, if X is empty."""
    if n_rows == 0 or n_cols == 0:
        from sklearn.utils import check_array

        check_array(np.empty((n_rows, n_cols)), estimator=estimator)


def _validated_blocks(blocks: ArrayBlocks, estimator) -> Iterator[np.ndarray]:
    for block in blocks():
        if len(block):
            yield _validated(block, estimator)


def _first_dtype(blocks: ArrayBlocks, estimator) -> np.dtype:
    for block in _validated_blocks(blocks, estimator):
        return block.dtype
    return np.dtype(np.float64)


def fit_standard_scaler(blocks: ArrayBlocks, n_rows: int, n_cols: int, max_rows: int | None = None):
    """``StandardScaler().fit(X)`` for ``X`` streamed as row blocks.

    ``blocks()`` must yield the rows of ``X`` in order (any block sizes), each
    block the same dtype ``X`` would have; it is called twice, because the fit
    is numpy's two-pass mean and variance. Reproduces scikit-learn's dense
    ``partial_fit`` / ``_incremental_mean_and_var`` for a first call with no
    sample weights.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.preprocessing._data import _handle_zeros_in_scale, _is_constant_feature

    scaler = StandardScaler()
    _check_shape(n_rows, n_cols, scaler)
    max_rows = max_rows or _block_rows_for(n_cols)
    dtype = _first_dtype(blocks, scaler)
    casting = dtype != np.float64

    # Pass 1: new_sum = nansum(X, axis=0) and the NaN counts.
    sums = _ColumnSum(n_rows, n_cols, casting, max_rows)
    nan_counts = np.zeros(n_cols, dtype=np.int64)
    for segment in _rechunk(_validated_blocks(blocks, scaler), sums.segment_sizes(), n_cols):
        nan_mask = np.isnan(segment)
        nan_counts += nan_mask.sum(axis=0)
        sums.add(np.nansum(segment, axis=0, dtype=np.float64))
    new_sum = sums.total()
    any_nan = bool(nan_counts.any())
    sum_op = np.nansum if any_nan else np.sum

    last_sample_count = np.zeros(n_cols, dtype=np.float64)
    last_sum = 0.0 * last_sample_count
    new_sample_count = n_rows - nan_counts.astype(np.float64)
    updated_sample_count = last_sample_count + new_sample_count
    updated_mean = (last_sum + new_sum) / updated_sample_count

    # Pass 2: temp = X - T is float64 whatever X is, so this pass sums float64.
    T = new_sum / new_sample_count
    corrections = _ColumnSum(n_rows, n_cols, False, max_rows)
    squares = _ColumnSum(n_rows, n_cols, False, max_rows)
    for segment in _rechunk(_validated_blocks(blocks, scaler), corrections.segment_sizes(), n_cols):
        temp = segment - T
        corrections.add(sum_op(temp, axis=0))
        temp **= 2
        squares.add(sum_op(temp, axis=0))
    correction = corrections.total()
    new_unnormalized_variance = squares.total()

    new_unnormalized_variance -= correction**2 / new_sample_count
    last_unnormalized_variance = 0.0 * last_sample_count
    with np.errstate(divide="ignore", invalid="ignore"):
        last_over_new_count = last_sample_count / new_sample_count
        updated_unnormalized_variance = (
            last_unnormalized_variance
            + new_unnormalized_variance
            + last_over_new_count / updated_sample_count * (last_sum / last_over_new_count - new_sum) ** 2
        )
    zeros = last_sample_count == 0
    updated_unnormalized_variance[zeros] = new_unnormalized_variance[zeros]
    updated_variance = updated_unnormalized_variance / updated_sample_count

    # Attributes in the order fit() creates them, so the fitted object is the same.
    scaler.n_features_in_ = n_cols
    n_samples_seen = updated_sample_count
    if np.max(n_samples_seen) == np.min(n_samples_seen):
        n_samples_seen = n_samples_seen[0]
    scaler.n_samples_seen_ = n_samples_seen
    scaler.mean_ = updated_mean
    scaler.var_ = updated_variance
    constant_mask = _is_constant_feature(scaler.var_, scaler.mean_, scaler.n_samples_seen_)
    scaler.scale_ = _handle_zeros_in_scale(np.sqrt(scaler.var_), copy=False, constant_mask=constant_mask)
    return scaler


def fit_minmax_scaler(blocks: ArrayBlocks, n_rows: int, n_cols: int):
    """``MinMaxScaler().fit(X)`` for ``X`` streamed as row blocks.

    The fit depends on X only through its per-column NaN-ignoring minimum and
    maximum, which are exact in any order, so scikit-learn is handed a two-row
    array of those and its own arithmetic does the rest; ``n_samples_seen_`` is
    then set to the real row count.
    """
    import warnings

    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler()
    _check_shape(n_rows, n_cols, scaler)
    low = high = None
    dtype = np.dtype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # an all-NaN block column
        for block in _validated_blocks(blocks, scaler):
            dtype = block.dtype
            block_low = np.nanmin(block, axis=0)
            block_high = np.nanmax(block, axis=0)
            low = block_low if low is None else np.fmin(low, block_low)
            high = block_high if high is None else np.fmax(high, block_high)
    scaler.partial_fit(np.vstack([low, high]).astype(dtype, copy=False))
    scaler.n_samples_seen_ = n_rows
    return scaler


# --- Order statistics --------------------------------------------------------


def _float_keys(values: np.ndarray, key_bits: int) -> np.ndarray:
    """Order-preserving unsigned keys (as uint64) for non-NaN floats."""
    if key_bits == 32:
        bits = values.astype(np.float32).view(np.uint32).astype(np.uint64)
        sign = np.uint64(1 << 31)
        full = np.uint64(0xFFFFFFFF)
    else:
        bits = np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)
        sign = np.uint64(1 << 63)
        full = np.uint64(0xFFFFFFFFFFFFFFFF)
    negative = (bits & sign) != 0
    return np.where(negative, bits ^ full, bits | sign)


def _key_values(keys: np.ndarray, key_bits: int) -> np.ndarray:
    """Inverse of :func:`_float_keys`, as float64."""
    keys = np.asarray(keys, dtype=np.uint64)
    if key_bits == 32:
        sign = np.uint64(1 << 31)
        full = np.uint64(0xFFFFFFFF)
        bits = np.where((keys & sign) != 0, keys ^ sign, keys ^ full).astype(np.uint32)
        return bits.view(np.float32).astype(np.float64)
    sign = np.uint64(1 << 63)
    full = np.uint64(0xFFFFFFFFFFFFFFFF)
    bits = np.where((keys & sign) != 0, keys ^ sign, keys ^ full)
    return bits.view(np.float64)


@dataclass
class _Target:
    """One wanted rank of one (group, column), narrowed one key digit per pass."""

    group: int
    column: int
    rank: int  # rank still wanted inside the current bucket
    prefix: int = 0  # high key bits fixed so far
    fixed: int = 0  # how many high bits `prefix` holds
    count: int = 0  # values in the current bucket
    collect: bool = False  # the bucket is small: gather it and partition directly
    key: int | None = None  # the resolved key

    @property
    def bucket(self) -> tuple[int, int, int, int]:
        return (self.group, self.column, self.prefix, self.fixed)


GroupedBlocks = Callable[[], Iterable[tuple[np.ndarray, np.ndarray]]]


def _digit_bits(n_histograms: int, bits_left: int) -> int:
    """Widest digit (4-16 bits) whose histograms fit the memory budget."""
    bits = 16
    while bits > 4 and n_histograms * (1 << bits) * 8 > _HIST_BUDGET_BYTES:
        bits -= 1
    return max(1, min(bits, bits_left))


def _grouped_keys(
    groups: np.ndarray, values: np.ndarray, n_groups: int, key_bits: int, cells: set[tuple[int, int]] | None
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield ``(group, column, keys)`` for the non-NaN values of every wanted cell of one block."""
    groups = np.asarray(groups)
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError(f"values must be 2-D (rows, columns), got shape {values.shape}")
    present = [int(g) for g in np.unique(groups) if 0 <= g < n_groups]
    rows_of = {g: (slice(None) if len(present) == 1 and bool((groups == g).all()) else groups == g) for g in present}
    for column in range(values.shape[1]):
        column_values = values[:, column]
        for group in present:
            if cells is not None and (group, column) not in cells:
                continue
            cell = column_values[rows_of[group]]
            cell = cell[~np.isnan(cell)]
            if cell.size:
                yield column, group, _float_keys(cell, key_bits)


def _descend(target: _Target, hist: np.ndarray, step: int, key_bits: int) -> None:
    """Move ``target`` into the digit bucket that holds its rank."""
    cumulative = np.cumsum(hist)
    digit = int(np.searchsorted(cumulative, target.rank, side="right"))
    before = int(cumulative[digit - 1]) if digit else 0
    target.rank -= before
    target.prefix = (target.prefix << step) | digit
    target.fixed += step
    target.count = int(hist[digit])
    if target.fixed >= key_bits:
        target.key = target.prefix
    elif int(hist[digit]) <= _COLLECT_MAX:
        target.collect = True


def _limit_collected(pending: list[_Target]) -> None:
    """Histogram the largest collect buckets one more digit until the rest fit _COLLECT_BUDGET."""
    sizes: dict[tuple[int, int, int, int], int] = {}
    for target in pending:
        if target.collect:
            sizes[target.bucket] = target.count
    total = sum(sizes.values())
    for bucket, size in sorted(sizes.items(), key=lambda item: -item[1]):
        if total <= _COLLECT_BUDGET:
            break
        total -= size
        for target in pending:
            if target.bucket == bucket:
                target.collect = False


def order_statistics(
    blocks: GroupedBlocks,
    n_groups: int,
    n_cols: int,
    ranks_for_counts: Callable[[np.ndarray], np.ndarray],
    key_bits: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact k-th smallest non-NaN values per (group, column), over repeated passes.

    ``blocks()`` yields ``(group_codes, values)``: an int array of row group
    codes in ``[0, n_groups)`` (-1 = the row belongs to no group) and a float
    ``(rows, n_cols)`` array in which NaN marks an absent value. It is called
    once per pass; infinities are ordinary values.

    ``ranks_for_counts(counts)`` receives the ``(n_groups, n_cols)`` non-NaN
    counts and returns ``(n_groups, n_cols, T)`` 0-based ranks, -1 where none
    is wanted. ``key_bits=32`` is valid only when every value is exactly a
    float32 (it halves the passes).

    Returns ``(counts, values)``; ``values`` is shaped like the ranks and holds
    NaN where the rank was -1.
    """
    if key_bits not in (32, 64):
        raise ValueError(f"key_bits must be 32 or 64, got {key_bits}")
    step = _digit_bits(n_groups * n_cols, key_bits)
    first = np.zeros((n_groups, n_cols, 1 << step), dtype=np.int64)
    for groups, values in blocks():
        for column, group, keys in _grouped_keys(groups, values, n_groups, key_bits, None):
            digits = (keys >> np.uint64(key_bits - step)).astype(np.intp)
            first[group, column] += np.bincount(digits, minlength=1 << step)
    counts = first.sum(axis=2)

    ranks = np.asarray(ranks_for_counts(counts), dtype=np.int64)
    if ranks.ndim != 3 or ranks.shape[:2] != (n_groups, n_cols):
        raise ValueError(f"ranks_for_counts must return shape ({n_groups}, {n_cols}, T); got {ranks.shape}")
    targets: dict[tuple[int, int, int], _Target] = {}
    for group, column, slot in zip(*np.nonzero(ranks >= 0), strict=True):
        rank = int(ranks[group, column, slot])
        if rank >= counts[group, column]:
            raise ValueError(
                f"Rank {rank} requested for group {group}, column {column}, which has only "
                f"{counts[group, column]} non-NaN value(s)."
            )
        wanted = (int(group), int(column), rank)
        if wanted not in targets:
            target = _Target(group=wanted[0], column=wanted[1], rank=rank)
            _descend(target, first[group, column], step, key_bits)
            targets[wanted] = target
    del first

    pending = [t for t in targets.values() if t.key is None]
    while pending:
        _limit_collected(pending)
        histogrammed = [t for t in pending if not t.collect]
        buckets = {t.bucket for t in histogrammed}
        step = _digit_bits(len(buckets), min((key_bits - t.fixed for t in histogrammed), default=16))
        hists = {bucket: np.zeros(1 << step, dtype=np.int64) for bucket in buckets}
        collected: dict[tuple[int, int, int, int], list[np.ndarray]] = {t.bucket: [] for t in pending if t.collect}
        work: dict[tuple[int, int], list[tuple[tuple[int, int, int, int], bool]]] = {}
        for bucket in hists:
            work.setdefault(bucket[:2], []).append((bucket, False))
        for bucket in collected:
            work.setdefault(bucket[:2], []).append((bucket, True))
        for groups, values in blocks():
            for column, group, keys in _grouped_keys(groups, values, n_groups, key_bits, set(work)):
                for bucket, collect in work[(group, column)]:
                    _, _, prefix, fixed = bucket
                    keys_in = keys[(keys >> np.uint64(key_bits - fixed)) == np.uint64(prefix)] if fixed else keys
                    if collect:
                        collected[bucket].append(keys_in)
                    else:
                        shift = np.uint64(key_bits - fixed - step)
                        digits = ((keys_in >> shift) & np.uint64((1 << step) - 1)).astype(np.intp)
                        hists[bucket] += np.bincount(digits, minlength=1 << step)
        for target in pending:
            if target.collect:
                keys_in = np.concatenate(collected[target.bucket])
                target.key = int(np.partition(keys_in, target.rank)[target.rank])
            else:
                _descend(target, hists[target.bucket], step, key_bits)
        pending = [t for t in targets.values() if t.key is None]

    out = np.full(ranks.shape, np.nan, dtype=np.float64)
    for (group, column, rank), target in targets.items():
        assert target.key is not None
        value = _key_values(np.array([target.key], dtype=np.uint64), key_bits)[0]
        out[group, column][ranks[group, column] == rank] = value
    return counts, out


# --- Medians and quantiles from order statistics -----------------------------


def median_ranks(counts: np.ndarray) -> np.ndarray:
    """The two middle ranks numpy's median averages (equal for an odd count); -1 for an empty cell."""
    counts = np.asarray(counts, dtype=np.int64)
    ranks = np.stack([(counts - 1) // 2, counts // 2], axis=-1)
    ranks[counts == 0] = -1
    return ranks


def median_from_ranks(low: np.ndarray, high: np.ndarray, counts: np.ndarray, dtype=np.float64) -> np.ndarray:
    """``np.median`` of a cell, given its two middle order statistics.

    np.median returns ``np.mean`` of the one or two middle elements, and that
    mean is ``(0.0 + a [+ b]) / count`` in the array's own dtype (the 0.0 is the
    sum's identity). Empty cells come back NaN.
    """
    dtype = np.dtype(dtype)
    zero = dtype.type(0)
    low = np.asarray(low).astype(dtype)
    high = np.asarray(high).astype(dtype)
    odd = np.asarray(counts) % 2 == 1
    with np.errstate(invalid="ignore"):
        result = np.where(odd, (zero + low) / dtype.type(1), ((zero + low) + high) / dtype.type(2))
    return np.where(np.asarray(counts) == 0, dtype.type(np.nan), result).astype(dtype)


def _nanmedian_small_from_ranks(low: np.ndarray, high: np.ndarray, counts: np.ndarray, dtype) -> np.ndarray:
    """np.nanmedian's masked-array path (fewer than 600 rows): ``(0 + lo + hi) / 2``, lo == hi when odd."""
    dtype = np.dtype(dtype)
    zero = dtype.type(0)
    low = np.asarray(low).astype(dtype)
    high = np.asarray(high).astype(dtype)
    with np.errstate(invalid="ignore"):
        result = ((zero + low) + high) / dtype.type(2)
    return np.where(np.asarray(counts) == 0, dtype.type(np.nan), result).astype(dtype)


def exact_medians(
    blocks: GroupedBlocks, n_groups: int, n_cols: int, key_bits: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """``np.median`` (float64) of the non-NaN values of every (group, column).

    Returns ``(counts, medians)``; a cell with no values has median NaN.
    """
    counts, stats = order_statistics(blocks, n_groups, n_cols, median_ranks, key_bits=key_bits)
    return counts, median_from_ranks(stats[..., 0], stats[..., 1], counts)


_QUANTILE_RANGE = (25.0, 75.0)


def _quantile_positions(n: int, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """numpy's linear-method virtual index, neighbour ranks and gamma for ``n`` values."""
    virtual = (n - 1) * q
    previous = np.floor(virtual)
    above = virtual >= n - 1
    previous_index = np.where(above, -1, previous).astype(np.intp)
    next_index = np.where(above, -1, previous + 1).astype(np.intp)
    gamma = np.asarray(virtual - previous_index, dtype=virtual.dtype)
    # -1 is numpy's "last element", i.e. rank n - 1.
    previous_rank = np.where(previous_index < 0, n - 1, previous_index)
    next_rank = np.where(next_index < 0, n - 1, next_index)
    return previous_rank, next_rank, gamma


def _lerp(previous: np.ndarray, following: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """numpy's quantile interpolation (``_lerp``), operation for operation."""
    difference = following - previous
    result = np.add(previous, difference * gamma)
    np.subtract(
        following, difference * (1 - gamma), out=result, where=gamma >= 0.5, casting="unsafe", dtype=result.dtype
    )
    return result


def fit_robust_scaler(blocks: ArrayBlocks, n_rows: int, n_cols: int):
    """``RobustScaler().fit(X)`` for ``X`` streamed as row blocks.

    ``center_`` is ``np.nanmedian(X, axis=0)`` (numpy's masked path below 600
    rows, its per-column median above), ``scale_`` the 25-75 interquartile
    range from ``np.nanpercentile`` per column. ``blocks()`` is called once per
    selection pass.
    """
    from sklearn.preprocessing import RobustScaler
    from sklearn.preprocessing._data import _handle_zeros_in_scale

    scaler = RobustScaler()
    _check_shape(n_rows, n_cols, scaler)
    dtype = _first_dtype(blocks, scaler)
    key_bits = 32 if dtype == np.float32 else 64
    q = np.true_divide(_QUANTILE_RANGE, 100)

    def ranks(counts: np.ndarray) -> np.ndarray:
        out = np.full((1, n_cols, 6), -1, dtype=np.int64)
        for column, n in enumerate(counts[0]):
            n = int(n)
            if n == 0:
                continue
            previous, following, _ = _quantile_positions(n, q)
            out[0, column] = [(n - 1) // 2, n // 2, previous[0], following[0], previous[1], following[1]]
        return out

    def grouped() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for block in _validated_blocks(blocks, scaler):
            yield np.zeros(len(block), dtype=np.int64), block

    counts, stats = order_statistics(grouped, 1, n_cols, ranks, key_bits=key_bits)
    counts, stats = counts[0], stats[0]
    if n_rows < _NANMEDIAN_SMALL_ROWS:
        center = _nanmedian_small_from_ranks(stats[:, 0], stats[:, 1], counts, dtype)
    else:
        center = median_from_ranks(stats[:, 0], stats[:, 1], counts, dtype)

    quantiles = []
    for column in range(n_cols):
        n = int(counts[column])
        if n == 0:
            quantiles.append(np.full(q.shape, np.nan, dtype=dtype))
            continue
        _, _, gamma = _quantile_positions(n, q)
        previous = stats[column, [2, 4]].astype(dtype)
        following = stats[column, [3, 5]].astype(dtype)
        quantiles.append(_lerp(previous, following, gamma))
    quantile_table = np.transpose(quantiles)

    scaler.n_features_in_ = n_cols
    scaler.center_ = center
    scaler.scale_ = _handle_zeros_in_scale(quantile_table[1] - quantile_table[0], copy=False)
    return scaler
