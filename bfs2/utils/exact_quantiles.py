"""Exact order statistics and histograms of data that is read in pieces.

A volume too large for host RAM is read as z-slabs, so a statistic over the whole
volume (a percentile, a median, a histogram) has to be assembled from the slabs.
Everything here reproduces the NumPy call it replaces BIT FOR BIT, not
approximately: a streamed stage must write the same output as the in-RAM stage
wherever both run.

- ``np.percentile`` / ``np.median`` of ``n`` values depend only on ``n``, ``q``,
  the dtype and one or two order statistics. :func:`percentile_of_order_statistics`
  and :func:`median_of_order_statistics` take those order statistics and run
  NumPy's own interpolation code on them (``_get_indexes``, ``_get_gamma``,
  ``_lerp``), including the version differences in how ``q`` is promoted
  (NumPy 2.0 divides ``q`` in the array's float dtype; 2.1+ keeps it a weak
  Python float).
- The order statistics come from :class:`CountSelect` (integer data up to 16
  bits: one pass of value counts) or :class:`FloatSelect` (float32: two passes
  over the same values, 16 bits of an order-preserving key per pass).
- :class:`HistogramAccumulator` sums ``np.histogram`` over chunks with the range
  the whole-array call would have used; NumPy assigns each value to a bin on its
  own, so the counts are the same.
- :class:`WeightedValues` holds a multiset as distinct values with counts, so a
  transform of a counted sample (``|v - m|``, a clipped offset) is applied once
  per distinct value and its statistics still match the expanded array's.
- :class:`FlatSample` gathers ``flat[idx]`` for random flat indices across
  consecutive chunks, in the order of ``idx``.

This module imports only NumPy and the standard library. The Cellpose 3 denoise
runner runs in a separate environment that must not import ``bfs2`` and loads
this file by path; keep it that way.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.lib import _function_base_impl

# NumPy's private percentile machinery (stable across 2.0-2.5; the fuzz tests pin it).
_fbi: Any = _function_base_impl

__all__ = [
    "CountSelect",
    "FlatSample",
    "FloatSelect",
    "HistogramAccumulator",
    "WeightedValues",
    "float32_keys",
    "keys_to_float32",
    "median_of_order_statistics",
    "median_ranks",
    "percentile_of_order_statistics",
    "percentile_ranks",
]

_LINEAR = _fbi._QuantileMethods["linear"]
# NumPy >= 2.1 keeps a Python-scalar q weak so a float32 array interpolates in
# float32 with a float64 gamma; 2.0 instead divides q by the array's own float type.
_WEAK_Q = "weak_q" in inspect.signature(_fbi._quantile).parameters


def _quantile_fraction(q: float, dtype: np.dtype) -> tuple[np.ndarray, bool]:
    """``q / 100`` exactly as ``np.percentile`` forms it for an array of ``dtype``."""
    if _WEAK_Q:
        return np.true_divide(q, 100, out=...), type(q) in (int, float)
    fraction = np.true_divide(q, dtype.type(100) if dtype.kind == "f" else 100)
    return np.asanyarray(fraction), False


def percentile_of_order_statistics(n: int, q, kth: Callable[[int], object], dtype) -> Any:
    """``np.percentile(a, q)`` for a 1-D ``a`` of ``n`` values of ``dtype`` without NaN.

    ``q`` is a scalar or a 1-D array (its dtype matters, as it does to NumPy: a
    float32 ``q`` interpolates in float32). ``kth(i)`` returns the ``i``-th
    smallest value (0-based); only the order statistics the interpolation needs
    are requested.
    """
    if n <= 0:
        raise ValueError("percentile of an empty array")
    dtype = np.dtype(dtype)
    quantiles, weak = _quantile_fraction(q, dtype)
    virtual = np.asanyarray(_LINEAR["get_virtual_index"](n, quantiles))
    prev_i, next_i = _fbi._get_indexes(np.empty(0, dtype), virtual, n)
    gamma = _fbi._get_gamma(virtual, prev_i, _LINEAR)
    if virtual.ndim == 0:
        previous = dtype.type(kth(int(prev_i) % n))
        following = previous if int(next_i) == int(prev_i) else dtype.type(kth(int(next_i) % n))
    else:
        cache: dict[int, object] = {}

        def value(i: int):
            i = int(i) % n
            if i not in cache:
                cache[i] = kth(i)
            return cache[i]

        previous = np.array([value(i) for i in prev_i.ravel()], dtype=dtype).reshape(prev_i.shape)
        following = np.array([value(i) for i in next_i.ravel()], dtype=dtype).reshape(next_i.shape)
    if weak:
        gamma = float(gamma)
    else:
        gamma = gamma.reshape(virtual.shape)
    return _fbi._lerp(previous, following, gamma)


def percentile_ranks(n: int, q, dtype) -> list[int]:
    """The 0-based ranks ``np.percentile`` of ``n`` values of ``dtype`` interpolates between."""
    dtype = np.dtype(dtype)
    quantiles, _ = _quantile_fraction(q, dtype)
    virtual = np.asanyarray(_LINEAR["get_virtual_index"](n, quantiles))
    prev_i, next_i = _fbi._get_indexes(np.empty(0, dtype), virtual, n)
    return sorted({int(i) % n for i in (*np.ravel(prev_i), *np.ravel(next_i))})


def median_ranks(n: int) -> list[int]:
    """The 0-based ranks ``np.median`` of ``n`` values averages."""
    return [n // 2] if n % 2 else [n // 2 - 1, n // 2]


def median_of_order_statistics(n: int, kth: Callable[[int], object], dtype) -> np.generic:
    """``np.median(a)`` for a 1-D ``a`` of ``n`` values of ``dtype`` without NaN."""
    if n <= 0:
        raise ValueError("median of an empty array")
    half = n // 2
    middle = [kth(half)] if n % 2 else [kth(half - 1), kth(half)]
    # np.median takes the mean of the one or two middle elements of the partitioned
    # array along the axis; the same mean over the same values and dtype.
    return np.mean(np.array(middle, dtype=dtype), axis=0)


class CountSelect:
    """Exact order statistics of unsigned integer data of at most 16 bits, from value counts."""

    def __init__(self, dtype) -> None:
        self.dtype = np.dtype(dtype)
        if self.dtype.kind != "u" or self.dtype.itemsize > 2:
            raise ValueError(f"CountSelect needs uint8 or uint16 data, got {self.dtype}")
        self.counts = np.zeros(1 << (8 * self.dtype.itemsize), dtype=np.int64)
        self._cumulative: np.ndarray | None = None

    @property
    def n(self) -> int:
        return int(self.counts.sum())

    def add(self, values: np.ndarray) -> None:
        values = np.asarray(values)
        if values.dtype != self.dtype:
            raise TypeError(f"expected {self.dtype} values, got {values.dtype}")
        if values.size:
            self.counts += np.bincount(values.ravel(), minlength=self.counts.size)
            self._cumulative = None

    def add_counts(self, counts: np.ndarray) -> None:
        self.counts += counts
        self._cumulative = None

    def kth(self, k: int) -> int:
        if self._cumulative is None:
            self._cumulative = np.cumsum(self.counts)
        if not 0 <= k < int(self._cumulative[-1]):
            raise IndexError(f"order statistic {k} of {int(self._cumulative[-1])} values")
        return int(np.searchsorted(self._cumulative, k, side="right"))

    def min(self) -> int:
        return self.kth(0)

    def max(self) -> int:
        return self.kth(self.n - 1)

    def percentile(self, q: float, as_dtype=None) -> np.generic:
        """``np.percentile`` of the counted values held as ``as_dtype`` (default: their own dtype)."""
        return percentile_of_order_statistics(self.n, q, self.kth, as_dtype or self.dtype)

    def median(self, as_dtype=None) -> np.generic:
        return median_of_order_statistics(self.n, self.kth, as_dtype or self.dtype)


def float32_keys(values: np.ndarray) -> np.ndarray:
    """Order-preserving uint32 keys of float32 values (``a < b`` iff ``key(a) < key(b)``; -0.0 < +0.0)."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    negative = (bits >> np.uint32(31)).astype(bool)
    return np.where(negative, ~bits, bits | np.uint32(0x80000000))


def keys_to_float32(keys: np.ndarray) -> np.ndarray:
    keys = np.asarray(keys, dtype=np.uint32)
    positive = (keys >> np.uint32(31)).astype(bool)
    return np.where(positive, keys & np.uint32(0x7FFFFFFF), ~keys).view(np.float32)


class FloatSelect:
    """Exact order statistics of float32 data from passes over the same values.

    Pass 1 (:meth:`add`) counts the high 16 bits of each value's order-preserving
    key. :meth:`want` (ranks) and :meth:`want_value` (values to count up to) then
    name the few high-bit bins that must be resolved, and a refine round --
    :meth:`refine` over every value again, then :meth:`end_refine` -- counts the
    low 16 bits inside those bins only. Bins already resolved are not counted
    again, so a later round costs only what it adds.

    NaN values are counted (``nan_count``) and excluded, as ``np.nanpercentile``
    excludes them; ``np.percentile`` of data holding a NaN is NaN, which the
    caller checks. With ``finite_only`` +-inf are excluded as well (the
    ``np.where(np.isfinite(x), x, np.nan)`` then ``nanpercentile`` idiom).

    -0.0 and +0.0 are distinct keys here while NumPy compares them equal, so an
    order statistic that falls inside a run of mixed-sign zeros can differ in its
    sign bit only.
    """

    def __init__(self, *, finite_only: bool = False) -> None:
        self.finite_only = bool(finite_only)
        self.hi = np.zeros(1 << 16, dtype=np.int64)
        self.nan_count = 0
        self._done: dict[int, np.ndarray] = {}
        self._pending: dict[int, np.ndarray] = {}
        self._round_values = 0
        self._hi_cumulative: np.ndarray | None = None
        self._lo_cumulative: dict[int, np.ndarray] = {}

    @property
    def n(self) -> int:
        return int(self.hi.sum())

    def _keys(self, values: np.ndarray, *, count_nan: bool) -> np.ndarray:
        values = np.asarray(values)
        if values.dtype != np.float32:
            raise TypeError(f"FloatSelect needs float32 values, got {values.dtype}")
        flat = values.ravel()
        drop = ~np.isfinite(flat) if self.finite_only else np.isnan(flat)
        if drop.any():
            if count_nan:
                self.nan_count += int(np.isnan(flat).sum())
            flat = flat[~drop]
        return float32_keys(flat)

    def add(self, values: np.ndarray) -> None:
        """Pass 1: count the high key bits of ``values``."""
        if self._done or self._pending:
            raise RuntimeError("FloatSelect.add after want(): pass 1 is closed")
        keys = self._keys(values, count_nan=True)
        if keys.size:
            self.hi += np.bincount(keys >> np.uint32(16), minlength=1 << 16)
            self._hi_cumulative = None

    def _hi_bin(self, k: int) -> tuple[int, int]:
        if self._hi_cumulative is None:
            self._hi_cumulative = np.cumsum(self.hi)
        total = int(self._hi_cumulative[-1])
        if not 0 <= k < total:
            raise IndexError(f"order statistic {k} of {total} values")
        b = int(np.searchsorted(self._hi_cumulative, k, side="right"))
        below = int(self._hi_cumulative[b - 1]) if b else 0
        return b, k - below

    def _want_bin(self, b: int) -> None:
        if b not in self._done:
            self._pending.setdefault(b, np.zeros(1 << 16, dtype=np.int64))

    def want(self, ranks) -> None:
        """Name ranks (0-based) whose values :meth:`kth` will return after the next refine round."""
        for k in ranks:
            self._want_bin(self._hi_bin(int(k))[0])

    def want_value(self, value) -> None:
        """Name a float32 value :meth:`count_le` will count up to after the next refine round."""
        self._want_bin(int(float32_keys(np.array([value], dtype=np.float32))[0]) >> 16)

    def want_percentile(self, q: float, as_dtype=np.float32) -> None:
        """Name the ranks ``np.percentile`` of the values held as ``as_dtype`` interpolates between."""
        self.want(percentile_ranks(self.n, q, as_dtype))

    def want_median(self) -> None:
        self.want(median_ranks(self.n))

    def resolved(self, ranks) -> bool:
        """Whether every rank's bin is already resolved (no refine round needed for them)."""
        return all(self._hi_bin(int(k))[0] in self._done for k in ranks)

    @property
    def needs_refine(self) -> bool:
        """Whether a refine round is pending."""
        return bool(self._pending)

    def refine(self, values: np.ndarray) -> None:
        """Refine round: count the low key bits of ``values`` inside the pending bins (same values as pass 1)."""
        if not self._pending:
            return
        keys = self._keys(values, count_nan=False)
        self._round_values += int(keys.size)
        if not keys.size:
            return
        high = keys >> np.uint32(16)
        keep = np.isin(high, np.fromiter(self._pending, dtype=np.uint32))
        if not keep.any():
            return
        keys, high = keys[keep], high[keep]
        for b, counts in self._pending.items():
            sel = high == b
            if sel.any():
                counts += np.bincount(keys[sel] & np.uint32(0xFFFF), minlength=1 << 16)

    def end_refine(self) -> None:
        """Close the refine round, checking it saw exactly the values pass 1 did."""
        if not self._pending:
            return
        bad = [b for b, counts in self._pending.items() if int(counts.sum()) != int(self.hi[b])]
        if self._round_values != self.n or bad:
            raise RuntimeError(
                f"the refine round saw {self._round_values} values, pass 1 saw {self.n}"
                + (f" (key bins {bad[:4]} disagree)" if bad else "")
                + ": refine() must be fed exactly the values add() was"
            )
        self._done.update(self._pending)
        self._pending = {}
        self._round_values = 0

    def _lo_cumsum(self, b: int) -> np.ndarray:
        if b not in self._done:
            raise KeyError(f"key bin {b} was not resolved: want() it and run a refine round first")
        cumulative = self._lo_cumulative.get(b)
        if cumulative is None:
            cumulative = self._lo_cumulative[b] = np.cumsum(self._done[b])
        return cumulative

    def kth(self, k: int) -> np.float32:
        b, r = self._hi_bin(int(k))
        lo = int(np.searchsorted(self._lo_cumsum(b), r, side="right"))
        return keys_to_float32(np.array([(b << 16) | lo], dtype=np.uint32))[0]

    def count_le(self, value) -> int:
        """Number of values <= the float32 ``value`` (its bin must be resolved)."""
        key = int(float32_keys(np.array([value], dtype=np.float32))[0])
        b, lo = key >> 16, key & 0xFFFF
        if self._hi_cumulative is None:
            self._hi_cumulative = np.cumsum(self.hi)
        below = int(self._hi_cumulative[b - 1]) if b else 0
        return below + int(self._lo_cumsum(b)[lo]) if self.hi[b] else below

    def percentile(self, q: float, as_dtype=np.float32) -> np.generic:
        return percentile_of_order_statistics(self.n, q, self.kth, as_dtype)

    def median(self, as_dtype=np.float32) -> np.generic:
        return median_of_order_statistics(self.n, self.kth, as_dtype)


class WeightedValues:
    """A multiset of numbers as sorted distinct ``values`` with ``counts``.

    Its statistics are NumPy's on the expanded array (each value repeated
    ``count`` times, in any order): ``np.percentile``/``np.median`` depend only on
    order statistics, ``np.histogram`` assigns every value to a bin on its own, and
    ``(a > t).mean()`` is a count over ``n``. Build one with :meth:`merged` from
    values in any order; the constructor trusts that they are sorted and distinct.
    """

    def __init__(self, values: np.ndarray, counts: np.ndarray) -> None:
        self.values = np.asarray(values)
        self.counts = np.asarray(counts, dtype=np.int64)
        self._cumulative = np.cumsum(self.counts)

    @classmethod
    def merged(cls, values: np.ndarray, counts: np.ndarray) -> WeightedValues:
        """Sort ``values`` (with their ``counts``) and merge equal ones; zero counts are dropped."""
        values = np.asarray(values)
        counts = np.asarray(counts, dtype=np.int64)
        order = np.argsort(values, kind="stable")
        values, counts = values[order], counts[order]
        keep = counts > 0
        values, counts = values[keep], counts[keep]
        if values.size:
            starts = np.flatnonzero(np.concatenate(([True], values[1:] != values[:-1])))
            values, counts = values[starts], np.add.reduceat(counts, starts)
        return cls(values, counts)

    @property
    def n(self) -> int:
        return int(self._cumulative[-1]) if self._cumulative.size else 0

    @property
    def dtype(self) -> np.dtype:
        return self.values.dtype

    def __len__(self) -> int:
        return self.n

    def kth(self, k: int) -> np.generic:
        if not 0 <= k < self.n:
            raise IndexError(f"order statistic {k} of {self.n} values")
        return self.values[int(np.searchsorted(self._cumulative, k, side="right"))]

    def min(self) -> np.generic:
        return self.kth(0)

    def max(self) -> np.generic:
        return self.kth(self.n - 1)

    def percentile(self, q) -> Any:
        return percentile_of_order_statistics(self.n, q, self.kth, self.dtype)

    def median(self) -> np.generic:
        return median_of_order_statistics(self.n, self.kth, self.dtype)

    def count_above(self, t) -> int:
        """How many values are ``> t`` (compared the way the expanded array would be)."""
        return int(self.counts[self.values > t].sum())

    def where(self, keep: np.ndarray) -> WeightedValues:
        """The sub-multiset of the values for which the boolean ``keep`` (one per distinct value) holds."""
        return WeightedValues(self.values[keep], self.counts[keep])

    def histogram(self, bins: int, range=None) -> tuple[np.ndarray, np.ndarray]:
        """``np.histogram(expanded, bins, range)``; ``range=None`` means the values' own (min, max)."""
        if range is None and self.values.size:
            range = (self.values[0], self.values[-1])
        return np.histogram(self.values, bins=bins, range=range, weights=self.counts)


class HistogramAccumulator:
    """``np.histogram(a, bins, range=(first, last))`` summed over chunks of ``a``.

    Pass the range the whole-array call uses: ``(a.min(), a.max())`` as NumPy
    scalars of ``a``'s dtype when it was called without one.
    """

    def __init__(self, bins: int, first_edge, last_edge, dtype) -> None:
        self.bins = int(bins)
        self.range = (first_edge, last_edge)
        self.counts = np.zeros(self.bins, dtype=np.int64)
        self.edges = np.histogram(np.empty(0, dtype=dtype), bins=self.bins, range=self.range)[1]

    def add(self, values: np.ndarray) -> None:
        values = np.asarray(values)
        if values.size:
            self.counts += np.histogram(values, bins=self.bins, range=self.range)[0]


class FlatSample:
    """``flat[idx]`` of a volume read as consecutive C-order chunks, in the order of ``idx``."""

    def __init__(self, idx: np.ndarray, dtype=np.float32) -> None:
        idx = np.asarray(idx, dtype=np.int64)
        self._order = np.argsort(idx, kind="stable")
        self._sorted = idx[self._order]
        self.values = np.empty(idx.size, dtype=dtype)
        self._offset = 0
        self._next = 0

    def add(self, chunk: np.ndarray) -> None:
        flat = np.asarray(chunk).reshape(-1)
        end = self._offset + flat.size
        stop = int(np.searchsorted(self._sorted, end, side="left"))
        if stop > self._next:
            take = self._sorted[self._next : stop] - self._offset
            self.values[self._order[self._next : stop]] = flat[take]
            self._next = stop
        self._offset = end

    @property
    def complete(self) -> bool:
        return self._next == self._sorted.size
