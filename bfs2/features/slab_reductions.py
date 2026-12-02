"""Per-label reductions of a timepoint streamed in z-slabs, exactly as the whole-volume code.

``process_timepoint`` used to load the whole mask and every channel, relabel the whole mask
on the host and reduce it in one call (``gpu_label_reductions`` on the GPU path,
``_cpu_label_reductions_canonical`` on the CPU path). Host memory was 17-110 B per voxel
and the GPU held the whole volume, which caps a timepoint at roughly 1-2 Gvox.

Every metric is a sum, a count, a min or a max per label, so it can be accumulated slab by
slab into one global label space:

* **Labels.** A label gets a global id the first time a slab contains it
  (:class:`LabelRegistry`); at the end the ids are put in ascending label order, which is
  the order the whole-volume code reports (``np.unique`` of the mask).
* **CPU path, bit-for-bit.** scipy's ``ndimage.mean`` / ``standard_deviation`` /
  ``center_of_mass`` sum each label's voxels in C order with ``np.bincount`` (float64).
  ``np.add.at`` into a global accumulator, slab after slab in z order, performs the same
  additions in the same order, so the sums are identical. ``standard_deviation`` is
  scipy's centred two-pass formula, so it reads the slabs a second time with the final
  means. Min/max follow ``ndimage``'s sort-based semantics (min ignores NaN unless all
  values are NaN; max propagates NaN).
* **GPU path.** The same element-wise CuPy operations as ``gpu_label_reductions`` per slab,
  with ``bincount`` partials added into float64 accumulators. ``bincount``'s float64
  atomics make the whole-volume GPU sums order-nondeterministic already; with
  integer-valued intensities (``norm='none'`` on integer TIFFs) every sum is an exact
  integer below 2**53 and the result is identical for any slab size. The finalisation is
  the whole-volume code's, line for line.

The engine is written over ``xp`` (NumPy or CuPy) so the GPU arithmetic can be checked on a
CPU against a NumPy transliteration of ``gpu_label_reductions``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from .image_readers import ZSlabSource

# Target voxels per slab. 2**26 voxels is 256 MiB per float32 array: a slab's host and
# device working set stays at a few GiB whatever the volume size, while slabs remain
# large enough that per-slab overheads are negligible.
DEFAULT_SLAB_VOXELS = 1 << 26

GPU_STYLE_METRICS = ("voxels", "int_mean", "int_std", "min", "max", "centroid", "bbox")


def plan_zslabs(n_planes: int, plane_voxels: int, slab_voxels: int = DEFAULT_SLAB_VOXELS) -> list[tuple[int, int]]:
    """Split ``n_planes`` z-planes into ``[z0, z1)`` slabs of at most ``slab_voxels`` (>= 1 plane)."""
    if n_planes <= 0:
        return []
    depth = max(1, int(slab_voxels) // max(1, int(plane_voxels)))
    return [(z0, min(z0 + depth, n_planes)) for z0 in range(0, n_planes, depth)]


class LabelRegistry:
    """Assigns each label a global id on first sight; reports them in ascending label order."""

    def __init__(self) -> None:
        self._sorted_labels = np.zeros(0, dtype=np.int64)
        self._sorted_gids = np.zeros(0, dtype=np.int64)

    @property
    def size(self) -> int:
        return int(self._sorted_labels.size)

    def register(self, labels: np.ndarray) -> np.ndarray:
        """Global ids of the sorted, unique, non-zero ``labels`` (new ones are appended)."""
        labels = np.asarray(labels, dtype=np.int64)
        pos = np.searchsorted(self._sorted_labels, labels)
        found = np.zeros(labels.size, dtype=bool)
        inside = pos < self._sorted_labels.size
        found[inside] = self._sorted_labels[pos[inside]] == labels[inside]
        gids = np.empty(labels.size, dtype=np.int64)
        gids[found] = self._sorted_gids[pos[found]]
        new = labels[~found]
        if new.size:
            new_gids = np.arange(self.size, self.size + new.size, dtype=np.int64)
            gids[~found] = new_gids
            at = np.searchsorted(self._sorted_labels, new)
            self._sorted_labels = np.insert(self._sorted_labels, at, new)
            self._sorted_gids = np.insert(self._sorted_gids, at, new_gids)
        return gids

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        """``(labels_sorted, gid_of_rank)``: label values ascending and their global ids."""
        return self._sorted_labels.copy(), self._sorted_gids.copy()


class SlabLabels:
    """One mask slab described by runs of equal labels, each run inside one image row.

    Everything per voxel is derived from the runs on demand, so the CPU path never holds
    a slab-sized label array and the unique/relabel cost is O(runs) searches instead of
    O(voxels):

    * ``local`` (int32, slab-sized): the slab relabelled to ``1..n_local`` in ascending
      label order -- the whole-volume ``_relabel_sequential_view`` restricted to the
      slab's labels -- for the GPU path, which reduces it on the device.
    * ``gid_of_local[k]``: global id of local label ``k`` (``gid_of_local[0] = -1``).
    * ``fg_gid`` / :meth:`fg_coord`: global id and z/y/x of every foreground voxel in C
      order (ascending flat index), for the CPU path.
    """

    def __init__(self, mask_slab: np.ndarray, registry: LabelRegistry):
        mask_slab = np.ascontiguousarray(mask_slab)
        self.shape = tuple(int(n) for n in mask_slab.shape)
        _, y_size, x_size = self.shape
        flat = mask_slab.reshape(-1)
        self.size = int(flat.size)
        if self.size:
            change = np.empty(self.size, dtype=bool)
            change[0] = True
            np.not_equal(flat[1:], flat[:-1], out=change[1:])
            change[::x_size] = True  # break runs at every row start
            starts = np.flatnonzero(change)
            del change
        else:
            starts = np.zeros(0, dtype=np.int64)
        run_values = flat[starts]
        lengths = np.diff(np.append(starts, self.size))
        unique = np.unique(run_values[run_values != 0])
        self.n_local = int(unique.size)
        run_local = np.searchsorted(unique, run_values).astype(np.int32) + 1
        run_local[run_values == 0] = 0
        self.gid_of_local = np.concatenate((np.full(1, -1, dtype=np.int64), registry.register(unique)))
        self._run_local = run_local
        self._lengths = lengths
        fg = run_local != 0
        self._fg_starts = starts[fg]
        self._fg_lengths = lengths[fg]
        self._fg_run_local = run_local[fg]
        self.n_fg = int(self._fg_lengths.sum())
        self._plane = y_size * x_size
        self._x_size = x_size

    @property
    def local(self) -> np.ndarray:
        """The slab relabelled to local ids 1..n_local (0 = background), int32, flat."""
        return np.repeat(self._run_local, self._lengths)

    @property
    def fg_mask(self) -> np.ndarray:
        """Boolean foreground of the flat slab."""
        return np.repeat(self._run_local != 0, self._lengths)

    @property
    def fg_gid(self) -> np.ndarray:
        """Global label id of each foreground voxel, in C order."""
        return np.repeat(self.gid_of_local[self._fg_run_local], self._fg_lengths)

    def local_counts(self) -> np.ndarray:
        """Voxels per local label 1..n_local (int64)."""
        counts = np.zeros(self.n_local + 1, dtype=np.int64)
        np.add.at(counts, self._fg_run_local, self._fg_lengths)
        return counts[1:]

    def fg_coord(self, axis: str, z0: int = 0) -> np.ndarray:
        """``z`` (offset by ``z0``), ``y`` or ``x`` of each foreground voxel, in C order (int32)."""
        starts = self._fg_starts
        if axis == "z":
            return np.repeat((starts // self._plane + z0).astype(np.int32), self._fg_lengths)
        if axis == "y":
            return np.repeat(((starts % self._plane) // self._x_size).astype(np.int32), self._fg_lengths)
        if axis == "x":
            # Runs stay inside one row, so x advances by one along each run.
            offsets = np.arange(self.n_fg, dtype=np.int64) - np.repeat(
                np.cumsum(self._fg_lengths) - self._fg_lengths, self._fg_lengths
            )
            return (np.repeat(starts % self._x_size, self._fg_lengths) + offsets).astype(np.int32)
        raise ValueError(f"axis must be 'z', 'y' or 'x', got {axis!r}")


class _Accumulators:
    """Named per-label arrays that grow (amortised doubling) as new labels appear."""

    def __init__(self, xp: Any):
        self.xp = xp
        self.arrays: dict[str, Any] = {}
        self._fill: dict[str, float] = {}
        self.capacity = 0

    def add(self, name: str, dtype: Any, fill: float = 0) -> None:
        self.arrays[name] = self.xp.full(self.capacity, fill, dtype=dtype)
        self._fill[name] = fill

    def ensure(self, n: int) -> None:
        if n <= self.capacity:
            return
        new_capacity = max(n, 2 * self.capacity, 1024)
        for name, arr in self.arrays.items():
            grown = self.xp.full(new_capacity, self._fill[name], dtype=arr.dtype)
            grown[: arr.size] = arr
            self.arrays[name] = grown
        self.capacity = new_capacity

    def __getitem__(self, name: str) -> Any:
        return self.arrays[name]


def _check_metrics(metrics: Sequence[str]) -> set[str]:
    want = set(metrics)
    unknown = want - set(GPU_STYLE_METRICS)
    if unknown:
        raise ValueError(
            f"Streamed label reductions support {list(GPU_STYLE_METRICS)}; got {sorted(unknown)}. "
            "Medians and other order statistics need every voxel of a label at once."
        )
    return want


class GpuStyleReducer:
    """``gpu_label_reductions``, accumulated per slab. ``xp`` is CuPy in production."""

    def __init__(self, metrics: Sequence[str], xp: Any):
        self.xp = xp
        self.want = _check_metrics(metrics)
        want = self.want
        self.need_counts = bool(want & {"voxels", "int_mean", "int_std"})
        self.need_sums = bool(want & {"int_mean", "int_std", "centroid"})
        self.need_minmax = bool(want & {"min", "max"})
        self.need_coords = bool(want & {"centroid", "bbox"})
        acc = _Accumulators(xp)
        if self.need_counts:
            acc.add("counts", np.int64)
        if self.need_sums:
            acc.add("sums", np.float64)
        if "int_std" in want:
            acc.add("sums2", np.float64)
        if self.need_minmax:
            acc.add("vmin", np.float32, np.inf)
            acc.add("vmax", np.float32, -np.inf)
        if "centroid" in want:
            for name in ("sumz", "sumy", "sumx", "geo_sumz", "geo_sumy", "geo_sumx"):
                acc.add(name, np.float64)
            acc.add("geo_counts", np.int64)
        if "bbox" in want:
            for axis in "zyx":
                acc.add(f"{axis}min", np.float32, np.inf)
                acc.add(f"{axis}max", np.float32, -np.inf)
        self.acc = acc

    def add_slab(
        self, local: Any, gid_of_local: Any, n_local: int, val: Any, z0: int, shape: tuple[int, int, int]
    ) -> None:
        """Accumulate one slab: ``local``/``val`` flat on ``xp``, ``gid_of_local`` int64 on ``xp``."""
        if n_local == 0:
            return  # an all-background slab adds nothing (and cupy.bincount rejects empty input)
        xp = self.xp
        acc = self.acc
        bins = n_local + 1
        gid = gid_of_local[1:]
        if self.need_counts:
            acc["counts"][gid] += xp.bincount(local, minlength=bins)[1:]
        if self.need_sums:
            acc["sums"][gid] += xp.bincount(local, weights=val, minlength=bins)[1:]
        if "int_std" in self.want:
            acc["sums2"][gid] += xp.bincount(local, weights=val * val, minlength=bins)[1:]
        if self.need_minmax:
            vmin = xp.full((bins,), xp.inf, dtype=xp.float32)
            vmax = xp.full((bins,), -xp.inf, dtype=xp.float32)
            xp.minimum.at(vmin, local, val)
            xp.maximum.at(vmax, local, val)
            acc["vmin"][gid] = xp.minimum(acc["vmin"][gid], vmin[1:])
            acc["vmax"][gid] = xp.maximum(acc["vmax"][gid], vmax[1:])
        if self.need_coords:
            _, y_size, x_size = shape
            plane = y_size * x_size
            fg = xp.nonzero(local)[0]
            lf = local[fg]
            fg_i64 = fg.astype(xp.int64, copy=False) + z0 * plane
            zf_i = fg_i64 // plane
            rem_i = fg_i64 - zf_i * plane
            yf_i = rem_i // x_size
            xf_i = rem_i - yf_i * x_size
            zf = zf_i.astype(xp.float32, copy=False)
            yf = yf_i.astype(xp.float32, copy=False)
            xf = xf_i.astype(xp.float32, copy=False)
            if "centroid" in self.want:
                fg_val = val[fg]
                acc["sumz"][gid] += xp.bincount(lf, weights=fg_val * zf, minlength=bins)[1:]
                acc["sumy"][gid] += xp.bincount(lf, weights=fg_val * yf, minlength=bins)[1:]
                acc["sumx"][gid] += xp.bincount(lf, weights=fg_val * xf, minlength=bins)[1:]
                acc["geo_sumz"][gid] += xp.bincount(lf, weights=zf, minlength=bins)[1:]
                acc["geo_sumy"][gid] += xp.bincount(lf, weights=yf, minlength=bins)[1:]
                acc["geo_sumx"][gid] += xp.bincount(lf, weights=xf, minlength=bins)[1:]
                acc["geo_counts"][gid] += xp.bincount(lf, minlength=bins)[1:]
            if "bbox" in self.want:
                for axis, coord in (("z", zf), ("y", yf), ("x", xf)):
                    lo = xp.full((bins,), xp.inf, dtype=xp.float32)
                    hi = xp.full((bins,), -xp.inf, dtype=xp.float32)
                    xp.minimum.at(lo, lf, coord)
                    xp.maximum.at(hi, lf, coord)
                    acc[f"{axis}min"][gid] = xp.minimum(acc[f"{axis}min"][gid], lo[1:])
                    acc[f"{axis}max"][gid] = xp.maximum(acc[f"{axis}max"][gid], hi[1:])

    def finish(self, gid_of_rank: Any) -> dict[str, np.ndarray]:
        """The whole-volume function's output tail, applied to the accumulated arrays."""
        xp = self.xp
        want = self.want
        acc = self.acc

        def at(name: str) -> Any:
            return acc[name][gid_of_rank]

        def host(arr: Any) -> np.ndarray:
            return arr.get() if hasattr(arr, "get") else np.asarray(arr)

        out: dict[str, np.ndarray] = {}
        if "voxels" in want:
            out["gpu_voxels"] = host(at("counts")).astype(np.int64, copy=False)
        if "int_mean" in want:
            counts_l = at("counts").astype(xp.float32)
            sums_l = at("sums")
            mean_l = xp.where(counts_l != 0, sums_l / counts_l, xp.zeros_like(sums_l))
            out["gpu_int_mean"] = host(mean_l).astype(np.float32, copy=False)
        if "int_std" in want:
            counts_l = at("counts").astype(xp.float32)
            sums_l = at("sums")
            sums2_l = at("sums2")
            mean_l = xp.where(counts_l != 0, sums_l / counts_l, xp.zeros_like(sums_l))
            m2_l = xp.where(counts_l != 0, sums2_l / counts_l, xp.zeros_like(sums2_l))
            var_l = xp.maximum(m2_l - mean_l * mean_l, 0.0)
            out["gpu_int_std"] = host(xp.sqrt(var_l)).astype(np.float32, copy=False)
        if "min" in want:
            out["gpu_int_min"] = host(at("vmin")).astype(np.float32, copy=False)
        if "max" in want:
            out["gpu_int_max"] = host(at("vmax")).astype(np.float32, copy=False)
        if "centroid" in want:
            sums_l = at("sums")
            geo_counts_l = at("geo_counts").astype(xp.float32)
            nz = geo_counts_l != 0
            geo_z = xp.where(nz, at("geo_sumz") / geo_counts_l, xp.zeros_like(sums_l))
            geo_y = xp.where(nz, at("geo_sumy") / geo_counts_l, xp.zeros_like(sums_l))
            geo_x = xp.where(nz, at("geo_sumx") / geo_counts_l, xp.zeros_like(sums_l))
            wz = sums_l != 0
            out["gpu_centroid_z"] = host(xp.where(wz, at("sumz") / sums_l, geo_z)).astype(np.float32, copy=False)
            out["gpu_centroid_y"] = host(xp.where(wz, at("sumy") / sums_l, geo_y)).astype(np.float32, copy=False)
            out["gpu_centroid_x"] = host(xp.where(wz, at("sumx") / sums_l, geo_x)).astype(np.float32, copy=False)
        if "bbox" in want:
            for name in ("zmin", "zmax", "ymin", "ymax", "xmin", "xmax"):
                out[f"gpu_bbox_{name}"] = host(at(name)).astype(np.float32, copy=False)
        return out


class CpuCanonicalReducer:
    """``_cpu_label_reductions_canonical`` (scipy.ndimage), accumulated per slab, bit for bit."""

    def __init__(self, metrics: Sequence[str]):
        self.want = _check_metrics(metrics)
        want = self.want
        self.needs_second_pass = "int_std" in want
        acc = _Accumulators(np)
        acc.add("counts", np.int64)
        if want & {"int_mean", "int_std", "centroid"}:
            acc.add("sums", np.float64)
        if "int_std" in want:
            acc.add("sums_c", np.float64)
        if "min" in want:
            acc.add("vmin", np.float32, np.inf)
            acc.add("valid", np.int64)  # non-NaN values: an all-NaN label's minimum is NaN
        if "max" in want:
            acc.add("vmax", np.float32, -np.inf)
        if "centroid" in want:
            for name in ("wz", "wy", "wx", "gz", "gy", "gx"):
                acc.add(name, np.float64)
        if "bbox" in want:
            big = np.iinfo(np.int64).max
            for axis in "zyx":
                acc.add(f"{axis}min", np.int64, big)
                acc.add(f"{axis}max", np.int64, -1)
        self.acc = acc
        self._means: np.ndarray | None = None

    def add_slab(self, labels: SlabLabels, val: np.ndarray, z0: int) -> None:
        if labels.n_local == 0:
            return
        acc = self.acc
        want = self.want
        acc["counts"][labels.gid_of_local[1:]] += labels.local_counts()
        gid = labels.fg_gid
        vals = val.reshape(-1)[labels.fg_mask]  # C order, aligned with gid
        vals64 = vals.astype(np.float64) if (want & {"int_mean", "int_std", "centroid"}) else None
        if vals64 is not None:
            np.add.at(acc["sums"], gid, vals64)
        if "min" in want:
            nan = np.isnan(vals)
            if nan.any():
                finite = ~nan
                np.minimum.at(acc["vmin"], gid[finite], vals[finite])
                np.add.at(acc["valid"], gid[finite], 1)
            else:
                np.minimum.at(acc["vmin"], gid, vals)
                acc["valid"][labels.gid_of_local[1:]] += labels.local_counts()
            del nan
        if "max" in want:
            np.maximum.at(acc["vmax"], gid, vals)
        del vals
        for axis in "zyx" if want & {"centroid", "bbox"} else ():
            coord = labels.fg_coord(axis, z0)
            if "centroid" in want:
                coord64 = coord.astype(np.float64)
                np.add.at(acc[f"w{axis}"], gid, vals64 * coord64)
                np.add.at(acc[f"g{axis}"], gid, coord64)
                del coord64
            if "bbox" in want:
                np.minimum.at(acc[f"{axis}min"], gid, coord)
                np.maximum.at(acc[f"{axis}max"], gid, coord)
            del coord

    def start_second_pass(self) -> None:
        """Freeze the means the centred second pass subtracts (scipy's ``sums / counts``)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            self._means = self.acc["sums"] / self.acc["counts"]

    def add_slab_second_pass(self, labels: SlabLabels, val: np.ndarray) -> None:
        if labels.n_local == 0:
            return
        assert self._means is not None
        gid = labels.fg_gid
        centred = val.reshape(-1)[labels.fg_mask].astype(np.float64) - self._means[gid]
        np.add.at(self.acc["sums_c"], gid, centred * centred)

    def finish(self, gid_of_rank: np.ndarray) -> dict[str, np.ndarray]:
        acc = self.acc
        want = self.want
        counts = acc["counts"][gid_of_rank]
        red: dict[str, np.ndarray] = {}
        with np.errstate(invalid="ignore", divide="ignore"):
            if "voxels" in want:
                red["voxels"] = counts.astype(np.int64, copy=False)
            if "int_mean" in want:
                red["int_mean"] = acc["sums"][gid_of_rank] / counts.astype(np.float64)
            if "int_std" in want:
                red["int_std"] = np.sqrt(acc["sums_c"][gid_of_rank] / counts.astype(float))
            if "min" in want:
                vmin = acc["vmin"][gid_of_rank].copy()
                vmin[acc["valid"][gid_of_rank] == 0] = np.nan
                red["int_min"] = vmin.astype(np.float64)
            if "max" in want:
                red["int_max"] = acc["vmax"][gid_of_rank].astype(np.float64)
            if "centroid" in want:
                total = acc["sums"][gid_of_rank]
                n = counts.astype(np.float64)
                use_w = total > 0
                for axis in "zyx":
                    weighted = acc[f"w{axis}"][gid_of_rank] / total
                    geometric = acc[f"g{axis}"][gid_of_rank] / n
                    red[f"centroid_{axis}"] = np.where(use_w, weighted, geometric)
        if "bbox" in want:
            for name in ("zmin", "zmax", "ymin", "ymax", "xmin", "xmax"):
                red[f"bbox_{name}"] = acc[name][gid_of_rank].copy()
        return {f"gpu_{key}": value for key, value in red.items()}


def _iter_slabs(
    mask: ZSlabSource,
    images: Sequence[ZSlabSource],
    slab_voxels: int,
    read_pool: Any | None,
) -> Iterator[tuple[int, np.ndarray, list[np.ndarray]]]:
    """Yield ``(z0, mask_slab, image_slabs)`` in z order; images must match the mask's shape."""
    z_size, y_size, x_size = mask.shape
    for img in images:
        if tuple(img.shape) != tuple(mask.shape):
            raise ValueError(f"image shape {img.shape} does not match mask shape {mask.shape}")
    for z0, z1 in plan_zslabs(z_size, y_size * x_size, slab_voxels):
        if read_pool is None:
            mask_slab = mask.read(z0, z1)
            image_slabs = [img.read(z0, z1) for img in images]
        else:
            fm = read_pool.submit(mask.read, z0, z1)
            fis = [read_pool.submit(img.read, z0, z1) for img in images]
            mask_slab = fm.result()
            image_slabs = [f.result() for f in fis]
        yield z0, mask_slab, image_slabs


def reduce_labels_streamed(
    mask: ZSlabSource,
    images: Sequence[ZSlabSource],
    metrics: Sequence[str],
    *,
    backend: str,
    xp: Any = np,
    slab_voxels: int = DEFAULT_SLAB_VOXELS,
    device_section: Callable[[], contextlib.AbstractContextManager[Any]] | None = None,
    read_pool: Any | None = None,
) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """Per-label reductions of ``mask`` x each image, read and reduced one z-slab at a time.

    Parameters
    ----------
    backend : {"gpu", "cpu"}
        ``"gpu"`` reproduces ``gpu_label_reductions`` (on ``xp``, CuPy in production);
        ``"cpu"`` reproduces ``_cpu_label_reductions_canonical`` (NumPy, bit for bit).
    device_section : callable, optional
        Context manager factory entered around each slab's device work (the per-process
        GPU lock, device binding and cross-process semaphore). I/O happens outside it.

    Returns
    -------
    labels_sorted, per_image
        The non-zero labels in ascending order and, per image, the metric arrays aligned to
        them, keyed exactly as the whole-volume function keys its output.
    """
    if backend not in ("gpu", "cpu"):
        raise ValueError(f"backend must be 'gpu' or 'cpu', got {backend!r}")
    section = device_section or contextlib.nullcontext
    registry = LabelRegistry()
    shape = mask.shape

    if backend == "gpu":
        gpu_reducers = [GpuStyleReducer(metrics, xp) for _ in images]
        for z0, mask_slab, image_slabs in _iter_slabs(mask, images, slab_voxels, read_pool):
            labels = SlabLabels(mask_slab, registry)
            with section():
                local = xp.asarray(labels.local)
                gid_of_local = xp.asarray(labels.gid_of_local)
                for reducer, image_slab in zip(gpu_reducers, image_slabs, strict=True):
                    reducer.acc.ensure(registry.size)
                    val = xp.asarray(image_slab.reshape(-1), dtype=xp.float32)
                    reducer.add_slab(local, gid_of_local, labels.n_local, val, z0, shape)
                    del val
                del local, gid_of_local
        labels_sorted, gid_of_rank = registry.finish()
        with section():
            rank = xp.asarray(gid_of_rank)
            results = [reducer.finish(rank) for reducer in gpu_reducers]
        return labels_sorted, results

    cpu_reducers = [CpuCanonicalReducer(metrics) for _ in images]
    for z0, mask_slab, image_slabs in _iter_slabs(mask, images, slab_voxels, read_pool):
        labels = SlabLabels(mask_slab, registry)
        for cpu_reducer, image_slab in zip(cpu_reducers, image_slabs, strict=True):
            cpu_reducer.acc.ensure(registry.size)
            cpu_reducer.add_slab(labels, image_slab, z0)
    if any(r.needs_second_pass for r in cpu_reducers):
        for r in cpu_reducers:
            r.start_second_pass()
        second = LabelRegistry()
        for _z0, mask_slab, image_slabs in _iter_slabs(mask, images, slab_voxels, read_pool):
            # Same labels in the same order, so the same global ids: replaying the registry.
            labels = SlabLabels(mask_slab, second)
            for cpu_reducer, image_slab in zip(cpu_reducers, image_slabs, strict=True):
                if cpu_reducer.needs_second_pass:
                    cpu_reducer.add_slab_second_pass(labels, image_slab)
    labels_sorted, gid_of_rank = registry.finish()
    return labels_sorted, [r.finish(gid_of_rank) for r in cpu_reducers]
