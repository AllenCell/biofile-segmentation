"""``np.percentile`` of a volume without copying the volume.

``np.percentile`` flattens its input into a new array (a copy in the input's dtype) and
partitions that copy, once per call. On the segmentation path that is a copy of the ROI
subvolume, or of its tissue pixels after they were already gathered into another copy, for
every percentile taken.

:func:`exact_percentiles` returns what ``np.percentile`` returns, bit for bit and in the same
numpy dtype, while reading the data a slab at a time:

* uint8, uint16, int8 and int16 go through one histogram of the values;
* float32 goes through a two-pass radix select on the float bits (the top 16 bits of an
  order-preserving key, then the low 16 bits inside the selected buckets);
* the two order statistics around the virtual index are combined with numpy's own
  arithmetic for the ``linear`` method, including NumPy 2's weak promotion of a Python
  ``int``/``float`` percentile (a float32 volume then gives a float32 result).

Every other dtype goes to ``np.percentile`` itself. Order statistics do not depend on the
order of the elements, so reading slabs, or only the pixels a 2-D mask selects in each plane,
changes nothing.

Two differences from ``np.percentile`` remain, both in values that compare equal:

* a float32 input containing NaN gives NaN (as numpy does), but not necessarily the NaN
  payload numpy would pick;
* a float32 input holding both ``-0.0`` and ``+0.0`` orders ``-0.0`` first, while numpy's
  partition may return either at that rank. Every BFS stretch clips at 0 afterwards, which
  maps both to ``+0.0``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

# Elements per slab: bounds the per-slab temporaries (keys, masks, bincount's intp copy).
_SLAB_ELEMENTS = 1 << 22
_HALF = 1 << 16


def exact_percentiles(
    volume: np.ndarray,
    percentiles: Sequence[float],
    *,
    plane_mask: np.ndarray | None = None,
) -> tuple:
    """``tuple(np.percentile(data, p) for p in percentiles)`` without a copy of ``data``.

    ``data`` is ``volume``, or ``volume[:, plane_mask]`` when a boolean ``plane_mask`` of
    shape ``volume.shape[1:]`` is given (the ROI's tissue pixels in every plane).
    """
    volume = np.asarray(volume)
    if plane_mask is not None:
        plane_mask = np.asarray(plane_mask, dtype=bool)
        if volume.ndim < 2 or plane_mask.shape != volume.shape[1:]:
            raise ValueError(
                f"plane_mask has shape {plane_mask.shape} but must match the volume's planes "
                f"{volume.shape[1:]} (volume shape {volume.shape})."
            )
    dtype = volume.dtype
    if not _streamable(dtype):
        data = volume[:, plane_mask] if plane_mask is not None else volume
        return tuple(np.percentile(data, p) for p in percentiles)

    n = volume.size if plane_mask is None else volume.shape[0] * int(np.count_nonzero(plane_mask))
    if n == 0:
        raise IndexError("cannot take a percentile of an empty selection")

    slabs = lambda: _slabs(volume, plane_mask)  # noqa: E731 - re-iterable for the radix pass
    plans = [_percentile_plan(p, n) for p in percentiles]
    if dtype.kind in "ui":
        kth = _histogram_kth(slabs, dtype)
    else:
        kth = _float32_kth(slabs, {k for plan in plans for k in plan[:2]})
        if kth is None:  # the data holds NaN: numpy returns a NaN of the input dtype
            return tuple(dtype.type(np.nan) for _ in plans)
    return tuple(_lerp(kth(prev), kth(nxt), gamma) for prev, nxt, gamma in plans)


def _streamable(dtype: np.dtype) -> bool:
    return (dtype.kind in "ui" and dtype.itemsize <= 2) or dtype == np.float32


def _slabs(volume: np.ndarray, plane_mask: np.ndarray | None) -> Iterator[np.ndarray]:
    """The selected elements of ``volume``, as 1-D arrays of about ``_SLAB_ELEMENTS``."""
    if volume.ndim == 0:
        yield volume.reshape(1)
        return
    if volume.ndim == 1:
        for i in range(0, volume.shape[0], _SLAB_ELEMENTS):
            yield volume[i : i + _SLAB_ELEMENTS]
        return
    plane = int(np.prod(volume.shape[1:]))
    step = max(1, _SLAB_ELEMENTS // max(1, plane))
    for z in range(0, volume.shape[0], step):
        slab = volume[z : z + step]
        yield slab[:, plane_mask].reshape(-1) if plane_mask is not None else slab.reshape(-1)


def _percentile_plan(p, n: int) -> tuple[int, int, object]:
    """The two ranks and the weight ``np.percentile(x, p)`` interpolates between, for ``x.size == n``.

    Mirrors ``numpy.percentile`` -> ``_quantile`` -> ``_get_indexes`` / ``_get_gamma`` for the
    default ``linear`` method, in numpy's own dtypes, so the weight and the final interpolation
    come out exactly as numpy computes them.
    """
    if not isinstance(p, (int, float, np.integer, np.floating)):
        raise TypeError(f"percentile must be a real scalar, got {type(p).__name__}: {p!r}")
    weak_q = type(p) in (int, float)
    q = np.true_divide(p, 100, out=...)
    if not (q.min() >= 0 and q.max() <= 1):
        raise ValueError("Percentiles must be in the range [0, 100]")
    virtual = np.asanyarray((n - 1) * q)
    previous = np.floor(virtual, out=...)
    following = np.add(previous, 1, out=...)
    if virtual >= n - 1:
        previous[...] = -1
        following[...] = -1
    if virtual < 0:
        previous[...] = 0
        following[...] = 0
    previous_i = previous.astype(np.intp)
    following_i = following.astype(np.intp)
    gamma = np.asanyarray(np.asanyarray(virtual - previous_i), dtype=virtual.dtype)
    weight = float(gamma) if weak_q else gamma
    return int(previous_i) % n, int(following_i) % n, weight


def _lerp(a, b, t):
    """``numpy.lib._function_base_impl._lerp`` for scalar ``a``, ``b``: numpy's own operations."""
    diff_b_a = b - a
    lerp_interpolation = np.add(a, diff_b_a * t, out=...)
    np.subtract(
        b,
        diff_b_a * (1 - t),
        out=lerp_interpolation,
        where=t >= 0.5,
        casting="unsafe",
        dtype=type(lerp_interpolation.dtype),
    )
    return lerp_interpolation[()]


def _histogram_kth(slabs, dtype: np.dtype):
    """``k -> k-th smallest element`` from one histogram of an 8- or 16-bit integer volume."""
    bins = 1 << (8 * dtype.itemsize)
    offset = bins // 2 if dtype.kind == "i" else 0
    hist = np.zeros(bins, np.int64)
    for chunk in slabs():
        if offset:
            chunk = chunk.astype(np.int32) + offset
        hist += np.bincount(chunk, minlength=bins)
    cum = np.cumsum(hist)
    return lambda k: dtype.type(int(np.searchsorted(cum, k, side="right")) - offset)


def _float32_keys(chunk: np.ndarray) -> np.ndarray:
    """uint32 keys whose unsigned order is the float order (``-0.0`` just below ``+0.0``)."""
    bits = chunk.view(np.uint32)
    return np.where(bits >> 31, ~bits, bits | np.uint32(0x80000000)).astype(np.uint32, copy=False)


def _key_to_float32(key: int) -> np.float32:
    bits = key & 0x7FFFFFFF if key >> 31 else ~key & 0xFFFFFFFF
    return np.array([bits], np.uint32).view(np.float32)[0]


def _float32_kth(slabs, ranks: set[int]):
    """``k -> k-th smallest element`` for the given ranks of a float32 volume, or None if it holds NaN."""
    high = np.zeros(_HALF, np.int64)
    for chunk in slabs():
        if np.isnan(chunk).any():
            return None
        high += np.bincount(_float32_keys(chunk) >> 16, minlength=_HALF)
    cum_high = np.cumsum(high)
    bucket = {k: int(np.searchsorted(cum_high, k, side="right")) for k in ranks}
    low = {b: np.zeros(_HALF, np.int64) for b in set(bucket.values())}
    for chunk in slabs():
        keys = _float32_keys(chunk)
        top = keys >> 16
        for b, hist in low.items():
            selected = keys[top == b]
            if selected.size:
                hist += np.bincount(selected & np.uint32(0xFFFF), minlength=_HALF)
    cum_low = {b: np.cumsum(hist) for b, hist in low.items()}
    values = {}
    for k, b in bucket.items():
        below = int(cum_high[b - 1]) if b else 0
        j = int(np.searchsorted(cum_low[b], k - below, side="right"))
        values[k] = _key_to_float32((b << 16) | j)
    return values.__getitem__
