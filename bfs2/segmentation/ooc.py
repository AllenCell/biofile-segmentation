"""Out-of-core 3-D flows segmentation (seg_memfix ``ooc``): one volume of any size, in one piece.

:func:`run` is ``orchestrator.run_segmentation``'s 3-D flows path for one nuclei volume, optionally with a
cell (cytoplasm) volume, computed with every volume-sized array on a scratch disk and host RAM bounded by
``seg_ooc_ram_gb``:

1. input (:mod:`ooc_input`): the downsampled copy of each channel, read strip by strip;
2. ROI (:mod:`ooc_roi`): ``detect_roi_smart``'s GPU path (and its CPU 3-D component branch) streamed;
3. stretch percentiles: ``exact_percentiles`` on the scratch copy (the ``pct`` token's values);
4. network (:mod:`ooc_net`): the stretched, normalised input computed on the fly, Cellpose's ``run_3D``
   pass by pass over whole planes into a scratch ``yf``, the flow smoothing as a y-slab sweep;
5. masks (:mod:`ooc_masks`): block-wise dynamics with spilled destinations, Cellpose's tail on a memory map;
6. two compartments: ``harmonize_nuclei_cell_masks_fast`` (cell_by_nuclei) from overlap counts and sizes of
   the Cellpose-resolution masks weighted by each voxel's full-resolution multiplicity, and its ``expand_cells``
   boundary mode as one pointwise sweep over the Cellpose-resolution masks;
7. output: :class:`OocMasks`, whose pages are the un-cropped, upsampled (and relabelled) masks;
   ``save_segmentation_results`` writes them through tifffile page by page -- the same file as
   ``tifffile.imwrite`` of the whole array.

Every step returns what the in-RAM path returns, bit for bit; each module documents why. Options whose
in-RAM implementation is whole-volume and not reproduced here are refused (:func:`check_supported`),
never silently run through the in-RAM path.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.segmentation import band_run3d, blockwise_dynamics, ooc_input, ooc_masks, ooc_net, ooc_roi, ooc_store
from bfs2.segmentation.roi_detection import roi_time_budget
from bfs2.utils.trt_build_policy import fitted_batch_size

logger = logging.getLogger(__name__)

TOKEN = "ooc"

#: Cellpose functions whose computation this path repeats outside band_run3d / blockwise_dynamics' pins
#: (sha256 of each source, def line to last line, cellpose 4.2.1.1).
CELLPOSE_SOURCES: dict[str, str] = {
    "utils.fill_holes_and_remove_small_masks": "ef6f9ffbce55dfa40384c8321378d126e73f1d7889426876d7c194372b58cee9",
    "transforms.normalize_img": "cbe0bafc9dd8eb5279cb0f04b0e6932774092528c8654d62b7b44bbc2c23401d",
    "transforms.normalize99": "6d5c30c927f13ba2471f46ad6c0abadf1d62e696b2d19ec8c887f61781190488",
    "transforms.convert_image": "e3e0d151d00f15ca7dd1d622265380228b26b4e0a6984c885a120b8df762713a",
    "transforms._convert_image_3d": "bc80114bec5f764840be0e9ba5d4c880254dd06be827851dc5a8da50563c90d8",
}
#: skimage functions the ROI threshold twin repeats (inspect.getsource sha256, scikit-image 0.26).
SKIMAGE_SOURCES: dict[str, str] = {
    "skimage.filters.thresholding.threshold_otsu": "2ee30fd88e2c72f7fcde9e9ea94307ab2b346931597213045c51ee1a7fe96819",
    "skimage.filters.thresholding._validate_image_histogram": "25fd34065247ff110e42284fc4320371de0e4b584b6b995761ddc06260bdc7fd",
    "skimage.exposure.exposure.histogram": "6d9a9a6d1e82fd429bfe25e39a8944ef086b4ba06b434ce2929a5377afe6027f",
    "skimage.exposure.exposure._histogram": "389d04518062a620964aa7de4629327333adae80402539e88e9f81f0394c7dfd",
}


#: seg_boundary_mode values the out-of-core harmonisation reproduces (a whitelist: shave / reassign are refused).
#: test_harmonize_equals_harmonize_nuclei_cell_masks_fast runs each value through the in-RAM function, so a mode
#: whose in-RAM behaviour changes fails there instead of being reproduced wrongly.
BOUNDARY_MODES = ("none", "expand_cells")


class OocNotSupported(ValueError):
    """A setting the out-of-core path does not reproduce is on."""


def internals_changed() -> list[str]:
    """What differs from the Cellpose / scikit-image code this path repeats; empty when it matches."""
    import importlib

    problems = band_run3d.cellpose_internals_changed() + blockwise_dynamics.cellpose_internals_changed()
    root = band_run3d._cellpose_dir()
    if root is not None:
        names = tuple(CELLPOSE_SOURCES)
        stamp = tuple(
            (str(root / f"{m}.py"), *band_run3d._stat(root / f"{m}.py"))
            for m in sorted({n.split(".")[0] for n in names})
        )
        try:
            got = dict(band_run3d._hashes(stamp, names))
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            return [*problems, f"Cellpose source unreadable ({exc})"]
        problems += [f"cellpose {n} changed" for n, h in CELLPOSE_SOURCES.items() if got.get(n) != h]
    for name, digest in SKIMAGE_SOURCES.items():
        module, fn = name.rsplit(".", 1)
        try:
            src = inspect.getsource(getattr(importlib.import_module(module), fn))
        except (ImportError, AttributeError, OSError, TypeError):
            problems.append(f"{name} missing")
            continue
        if hashlib.sha256(src.encode()).hexdigest() != digest:
            problems.append(f"{name} changed")
    return sorted(set(problems))


# --------------------------------------------------------------------------------------------------
# Configuration (the values run_segmentation has parsed)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Stretch:
    """A compartment's preprocessing as run_segmentation resolved it (3-D flows prefix)."""

    enable: bool
    method: str
    norm3d: bool
    percentile: tuple[float, float]
    invert: bool = False
    smooth_radius: float = 0.0
    sharpen_radius: float = 0.0
    noise_floor_enable: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Compartment:
    method: str
    flow_threshold: float
    cellprob_threshold: float
    flow3D_smooth: float | list[float]
    min_size: int
    normalize: bool
    niter: int
    stretch: Stretch


@dataclass(frozen=True)
class Config:
    """run_segmentation's parsed settings for one out-of-core run."""

    downsample: int
    anisotropy: float
    batch_size: int
    #: the nuclei channel's 3-D flows preprocessing (also feeds the cell composite when nuclei are not segmented)
    nuclei_stretch: Stretch
    nuclei: Compartment | None
    cell: Compartment | None
    roi_enable: bool
    roi_method: str
    roi_percentile: float
    roi_padding: tuple[int, int, int]
    roi_top_z_include_margin: int
    roi_source: str
    roi_source_channel_index: int
    roi_viz_every_n: int
    gpu_roi_detection: bool
    multi_roi_enable: bool
    relabel_mode: str
    boundary_mode: str
    keep_unmatched: bool
    ensure_sequential: bool
    filter_cyto_by_nuclei: bool
    enable_filtering: bool
    enable_merged: bool
    fix_fragments_before: bool
    fix_fragments_after: bool
    #: seg_merge_fragments: :func:`run`'s ``merge_nuclei`` merges the nuclei (before the harmonisation, as in RAM)
    merge_fragments: bool
    save_preprocess_crops: bool
    save_preprocess_seg_crops: bool
    #: True when C0 would build the composite from the nuclei input BEFORE the nuclei eval (multi-GPU split)
    composite_before_nuclei_eval: bool = False
    #: seg_nuclei_method: it also preprocesses the cell composite's nuclei channel when nuclei are not segmented
    nuclei_method: str = "3d_flows"
    #: seg_fix_plane_bleed: needs the whole label volume in memory (plane_bleed.fix_plane_bleed)
    fix_plane_bleed: bool = False
    #: seg_mitotic_correction: needs the whole label and intensity volumes in memory (mitotic_correction.py)
    mitotic_correction: bool = False
    #: seg_tile_grid: "anchored" tiles the network on the absolute lattice (band_run3d)
    tile_grid: str = "anchored"
    #: seg_tile_grid_halo: anchored over the ROI grown by the dynamics halo, with real context beyond it
    tile_grid_halo: bool = False
    #: seg_reject_hot_specks: the bead filter reads the whole intensity image, so it is refused
    reject_hot_specks: bool = False
    #: seg_roi_timeout seconds (0 = no limit) and seg_skip_roi_if_slow, as in RAM (roi_detection.roi_time_budget)
    roi_timeout: float = 0.0
    skip_roi_if_slow: bool = True
    #: seg_roi_extend_dim_edges: grow the ROI through dim tissue at the specimen's edges, as in RAM
    roi_extend_dim_edges: bool = True


def check_supported(cfg: Config) -> None:
    """Raise :class:`OocNotSupported` naming every setting the out-of-core path does not reproduce."""
    bad: list[str] = []
    for name, comp in (("nuclei", cfg.nuclei), ("cell", cfg.cell)):
        if comp is None:
            continue
        if comp.method != "3d_flows":
            bad.append(f"{name} method {comp.method!r} (only 3d_flows)")
    if cfg.nuclei is None and cfg.cell is not None and cfg.nuclei_method != "3d_flows":
        bad.append(
            f"nuclei method {cfg.nuclei_method!r} (only 3d_flows: it preprocesses the cell composite's nuclei channel)"
        )
    stretches = [("nuclei", cfg.nuclei_stretch, cfg.nuclei.normalize if cfg.nuclei else True)]
    if cfg.cell is not None:
        stretches.append(("cell", cfg.cell.stretch, cfg.cell.normalize))
    for name, s, normalize in stretches:
        if s.enable and s.method != "percentile":
            bad.append(f"{name} stretch method {s.method!r} (only percentile)")
        if s.enable and not s.norm3d:
            bad.append(f"{name} per-slice stretch (norm3d false)")
        if s.invert:
            bad.append(f"{name} invert")
        if s.smooth_radius or s.sharpen_radius:
            bad.append(f"{name} smooth / sharpen radius")
        if s.noise_floor_enable:
            bad.append(f"{name} noise floor")
        if float(s.extra.get("tile_norm_blocksize") or 0) > 0:
            bad.append(f"{name} tile normalisation")
        if not s.enable and not normalize:
            bad.append(f"{name} with neither the stretch nor Cellpose normalisation")
    if cfg.nuclei is None and cfg.cell is None:
        bad.append("neither nuclei nor cells")
    if cfg.roi_enable and (cfg.multi_roi_enable or not cfg.gpu_roi_detection or cfg.roi_method != "robust"):
        bad.append(
            "ROI detection other than the single-ROI GPU robust path (multi-ROI, seg_gpu_roi false, or a non-robust method)"
        )
    if cfg.roi_enable and cfg.roi_source == "max":
        bad.append("ROI from a max projection (seg_roi_source max)")
    if cfg.enable_filtering:
        bad.append("object filtering (seg_obj_filtering)")
    if cfg.enable_merged:
        bad.append("merged-nuclei re-segmentation (seg_enable_merged)")
    if cfg.fix_fragments_before or cfg.fix_fragments_after:
        bad.append("fragment fixing (seg_fix_fragments_before / _after)")
    if cfg.reject_hot_specks:
        bad.append(
            "hot-speck rejection (seg_reject_hot_specks: it reads the whole intensity image; the fragment merge "
            "itself runs out of core)"
        )
    if cfg.fix_plane_bleed:
        bad.append("plane-bleed fix (seg_fix_plane_bleed)")
    if cfg.mitotic_correction:
        bad.append("mitotic mask correction (seg_mitotic_correction)")
    if cfg.save_preprocess_crops or cfg.save_preprocess_seg_crops:
        bad.append("debug crops (seg_save_preprocess_crops / _seg_crops)")
    if cfg.cell is not None:
        if cfg.relabel_mode not in ("cell_by_nuclei", "none"):
            bad.append(f"relabel mode {cfg.relabel_mode!r} (cell_by_nuclei or none)")
        if cfg.boundary_mode not in BOUNDARY_MODES:
            bad.append(f"boundary mode {cfg.boundary_mode!r}")
        if cfg.relabel_mode == "none" and cfg.filter_cyto_by_nuclei:
            bad.append("filter_cyto_by_nuclei")
    if bad:
        raise OocNotSupported(
            "seg_memfix ooc does not reproduce: " + "; ".join(bad) + ". Turn these off, or drop ooc to run in RAM."
        )


# --------------------------------------------------------------------------------------------------
# The result: masks on scratch, delivered page by page at full resolution
# --------------------------------------------------------------------------------------------------


def _narrowed(dtype: np.dtype, max_id: int) -> np.dtype:
    """tiff_writer.narrow_label_dtype's choice for labels 0..max_id."""
    if dtype.itemsize <= 2:
        return dtype
    if max_id < 2**16:
        return np.dtype(np.uint16)
    if max_id < 2**32 and dtype != np.uint32:
        return np.dtype(np.uint32)
    return dtype


class OocMasks:
    """A (Z, Y, X) label volume held at Cellpose resolution on scratch.

    Value at full-resolution voxel (z, y, x): ``lut[labels[z // f - z0, y // f - y0, x // f - x0]]`` inside the
    ROI box, ``lut[0]`` outside -- ``uncrop_and_upsample_masks`` followed by the harmonisation's label maps.
    """

    ndim = 3

    def __init__(
        self,
        labels: Any,
        *,
        full_shape: tuple[int, int, int],
        factor: int,
        box: tuple[int, int, int, int, int, int],
        present: np.ndarray,
        lut: np.ndarray | None = None,
        dtype: Any = None,
        info: dict[str, Any] | None = None,
        keep: Sequence[Any] = (),
    ):
        self.labels = labels
        self.full_shape = tuple(int(n) for n in full_shape)
        self.factor = int(factor)
        self.box = tuple(int(n) for n in box)
        self.present = np.asarray(present)
        self.lut = lut
        self.dtype = np.dtype(dtype if dtype is not None else (lut.dtype if lut is not None else labels.dtype))
        self.info = info or {}
        self._keep = list(keep)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.full_shape  # type: ignore[return-value]

    @property
    def size(self) -> int:
        return int(np.prod(self.full_shape))

    def _values(self) -> np.ndarray:
        """The distinct labels' output values (``present`` holds 0 whenever the ROI box leaves voxels outside)."""
        return self.present if self.lut is None else self.lut[self.present]

    def max(self) -> Any:
        values = self._values()
        return self.dtype.type(values.max() if values.size else 0)

    def unique(self) -> np.ndarray:
        """``np.unique`` of the full-resolution volume, from the label table (every Cellpose-resolution voxel of
        the box covers at least one full-resolution voxel, so no value is lost or gained by the upsampling)."""
        return np.unique(self._values()).astype(self.dtype, copy=False)

    def slab(self, z0: int, z1: int) -> np.ndarray:
        """Full-resolution planes ``z0..z1-1`` as one (n, Y, X) array in :attr:`dtype` (what :meth:`pages` yields
        for them), read from the planes of :attr:`labels` that cover them."""
        Z, Y, X = self.full_shape
        f = self.factor
        bz0, bz1, y0, y1, x0, x1 = self.box
        zero = self.dtype.type(0) if self.lut is None else self.lut[0]
        out = np.full((z1 - z0, Y, X), zero, self.dtype)
        zs = np.arange(z0, z1) // f
        inside = (zs >= bz0) & (zs < bz1)
        if inside.any():
            lo, hi = int(zs[inside][0]), int(zs[inside][-1]) + 1
            planes = np.asarray(self.labels[lo - bz0 : hi - bz0])
            if self.lut is not None:
                planes = self.lut[planes]
            up = planes[zs[inside] - lo]
            if f > 1:
                up = np.repeat(np.repeat(up, f, axis=1), f, axis=2)
            ys, xs = y0 * f, x0 * f
            ye, xe = min(Y, y1 * f), min(X, x1 * f)
            out[np.flatnonzero(inside), ys:ye, xs:xe] = up[:, : ye - ys, : xe - xs]
            ooc_store.release(self.labels, slice(lo - bz0, hi - bz0))
        return out

    def relabeled(self, lut: np.ndarray) -> OocMasks:
        """These masks with every value ``v`` replaced by ``lut[v]``: a new label map over the same scratch labels
        (no voxel is rewritten). Values at or above ``lut.size`` (none present) are kept."""
        table = np.arange(int(self.present.max()) + 1, dtype=self.dtype) if self.lut is None else self.lut.copy()
        inside = table < lut.size
        table[inside] = lut[table[inside]]
        z0, z1, y0, y1, x0, x1 = self.box
        return OocMasks(
            self.labels, full_shape=self.shape, factor=self.factor, box=(z0, z1, y0, y1, x0, x1),
            present=self.present, lut=table, dtype=self.dtype, info=self.info, keep=self._keep,
        )  # fmt: skip

    def narrowed_dtype(self) -> np.dtype:
        return _narrowed(self.dtype, int(self.max()))

    def pages(self, dtype: Any = None) -> Iterator[np.ndarray]:
        """Full-resolution z-planes (Y, X), in ``dtype`` (default: :meth:`narrowed_dtype`)."""
        dtype = np.dtype(dtype) if dtype is not None else self.narrowed_dtype()
        Z, Y, X = self.full_shape
        f = self.factor
        z0, z1, y0, y1, x0, x1 = self.box
        zero = self.dtype.type(0) if self.lut is None else self.lut[0]
        cached: tuple[int, np.ndarray] | None = None
        for z in range(Z):
            zs = z // f
            if not z0 <= zs < z1:
                yield np.full((Y, X), zero, dtype)
                continue
            if cached is None or cached[0] != zs:
                if cached is not None:
                    ooc_store.release(self.labels, cached[0] - z0)
                if zs + 1 < z1:
                    ooc_store.prefetch(self.labels, zs + 1 - z0)
                plane = np.asarray(self.labels[zs - z0])
                if self.lut is not None:
                    plane = self.lut[plane]
                ys, xs, ye, xe = y0 * f, x0 * f, min(Y, y1 * f), min(X, x1 * f)
                page = np.empty((Y, X), dtype)
                page[:ys] = zero
                page[ye:] = zero
                page[ys:ye, :xs] = zero
                page[ys:ye, xe:] = zero
                # One strided write per (dy, dx) offset: np.repeat built two upsampled copies first and filled
                # the whole page before overwriting it, 5x slower on a 31040 x 48672 page.
                for dy in range(f):
                    for dx in range(f):
                        dst = page[ys + dy : ye : f, xs + dx : xe : f]
                        dst[...] = plane[: dst.shape[0], : dst.shape[1]]
                cached = (zs, page)
            yield cached[1]

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        """The whole full-resolution volume (for tests and small volumes), in :attr:`dtype`.

        Refuses (MemoryError) when it would take more than half the RAM available: a caller that needs the
        array of an out-of-core volume is a caller to rewrite (:meth:`pages`, :meth:`unique`, :meth:`max`,
        :meth:`write_tiff`), not one to let the OOM killer end.
        """
        from bfs2.utils.memory import available_ram_bytes

        out_dtype = np.dtype(dtype or self.dtype)
        nbytes = self.size * out_dtype.itemsize
        available = available_ram_bytes()
        if nbytes > available // 2:
            raise MemoryError(
                f"OocMasks: the full-resolution {self.full_shape} {out_dtype} volume is {nbytes / 2**30:.1f} GiB, "
                f"more than half of the {available / 2**30:.1f} GiB available. Use pages(), unique(), max() or "
                "write_tiff() instead of materialising it."
            )
        out = np.empty(self.full_shape, out_dtype)
        for z, page in enumerate(self.pages(self.dtype)):
            out[z] = page
        return out

    def write_tiff(self, path: str | Path) -> None:
        """``save_segmentation_results``' writer (zstd 3 + predictor, zlib fallback), one page at a time.

        The in-RAM writer falls back to zlib when the zstd write raises -- in practice, when no zstd codec is
        installed. Here the write also reads the scratch, so the fallback is decided up front by encoding one
        small page with zstd; a failure in the real write (scratch I/O, disk full) is raised, not hidden.
        """
        import tifffile

        from bfs2.utils.path_utils import win_safe_path
        from bfs2.utils.tiff_writer import mask_rowsperstrip, needs_bigtiff

        dtype = self.narrowed_dtype()
        safe = win_safe_path(Path(path))
        kw: dict[str, Any] = {"compression": "zstd", "compressionargs": {"level": 3}, "predictor": True}
        try:
            tifffile.imwrite(io.BytesIO(), np.zeros((2, 8, 8), dtype), **kw)
        except Exception as e:  # noqa: BLE001 - save_segmentation_results' zlib fallback
            logger.warning(f"zstd TIFF compression unavailable ({type(e).__name__}: {e}); writing {safe} with zlib")
            kw = {"compression": "zlib", "predictor": True}
        # tifffile picks BigTIFF on its own only for uncompressed data, so a compressed volume whose file
        # passes 4 GiB raised struct.error part-way through the write.
        kw["bigtiff"] = needs_bigtiff(self.size * dtype.itemsize)
        kw["rowsperstrip"] = mask_rowsperstrip(self.full_shape[2], dtype.itemsize)
        with open(safe, "wb") as fh:
            tifffile.imwrite(fh, self.pages(dtype), shape=self.full_shape, dtype=dtype, **kw)


# --------------------------------------------------------------------------------------------------
# Harmonisation from weighted Cellpose-resolution counts
# --------------------------------------------------------------------------------------------------


def _axis_weights(n_full: int, factor: int, lo: int, hi: int) -> np.ndarray:
    """Full-resolution voxels per downsampled index ``lo..hi-1`` of an axis of ``n_full`` voxels."""
    idx = np.arange(lo, hi, dtype=np.int64)
    return np.minimum(factor, n_full - idx * factor).astype(np.int64)


def _weighted_stats(nuc: Any, cyto: Any, weights: tuple[np.ndarray, np.ndarray, np.ndarray], budget: int):
    """Full-resolution label sizes and nucleus/cell overlaps of the two masks (both > 0), as int64."""
    wz, wy, wx = weights
    w2 = (wy[:, None] * wx[None, :]).reshape(-1).astype(np.float64)
    n_size = np.zeros(1, np.float64)
    c_size = np.zeros(1, np.float64)
    keys: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    planes = ooc_masks._slab_planes(nuc, budget, 48)
    c_max = int(ooc_masks.label_counts(cyto, budget).size - 1)
    max_cyto = c_max + 1
    for z in range(0, nuc.shape[0], planes):
        n_slab = np.asarray(nuc[z : z + planes])
        c_slab = np.asarray(cyto[z : z + planes])
        for k in range(n_slab.shape[0]):
            n = n_slab[k].reshape(-1).astype(np.int64)
            c = c_slab[k].reshape(-1).astype(np.int64)
            wk = w2 * float(wz[z + k])
            bn = np.asarray(np.bincount(n, weights=wk), dtype=np.float64)
            bc = np.asarray(np.bincount(c, weights=wk), dtype=np.float64)
            if bn.size > n_size.size:
                bn[: n_size.size] += n_size
                n_size = bn
            else:
                n_size[: bn.size] += bn
            if bc.size > c_size.size:
                bc[: c_size.size] += c_size
                c_size = bc
            else:
                c_size[: bc.size] += bc
            both = (n > 0) & (c > 0)
            if both.any():
                key = n[both] * max_cyto + c[both]
                u, inv = np.unique(key, return_inverse=True)
                keys.append(u)
                vals.append(np.bincount(inv, weights=wk[both]))
        if sum(k.size for k in keys) > budget // 32:
            mk, mv = _merge_keys(keys, vals)
            keys, vals = [mk], [mv]
    u, v = _merge_keys(keys, vals) if keys else (np.empty(0, np.int64), np.empty(0, np.float64))
    return np.rint(n_size).astype(np.int64), np.rint(c_size).astype(np.int64), u, np.rint(v).astype(np.int64), max_cyto


def _merge_keys(keys: list[np.ndarray], vals: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    k = np.concatenate(keys)
    v = np.concatenate(vals)
    u, inv = np.unique(k, return_inverse=True)
    return u, np.bincount(inv, weights=v)


@dataclass
class Harmonized:
    """The harmonised masks as OocMasks inputs: nuclei ``nuc_lut[nuclei]``; cells ``cell_lut[cells]`` (``cells``
    itself when ``cell_lut`` is None), ``cells`` holding the values ``cell_present`` (0 included when the ROI box
    leaves voxels outside)."""

    nuc_lut: np.ndarray
    cells: Any
    cell_present: np.ndarray
    cell_lut: np.ndarray | None
    info: dict[str, Any]


def _match_lut(
    nuc: Any,
    cyto: Any,
    nuc_present: np.ndarray,
    cyto_present: np.ndarray,
    weights: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    keep_unmatched: bool,
    budget: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """harmonize_nuclei_cell_masks_fast's cell_by_nuclei ``lut`` (raw cell id -> nucleus id), in its dtype."""
    n_size, c_size, keys, overlaps, max_cyto = _weighted_stats(nuc, cyto, weights, budget)
    nuc_ids = nuc_present[nuc_present > 0].astype(np.int64)
    cyto_ids = cyto_present[cyto_present > 0].astype(np.int64)
    nuc_sizes = {int(i): int(n_size[i]) for i in nuc_ids}
    cyto_sizes = {int(i): int(c_size[i]) for i in cyto_ids}
    cyto_best_match: dict[int, tuple[float, int]] = {}
    for key, overlap in zip(keys.tolist(), overlaps.tolist(), strict=True):
        nuc_id, cyto_id = int(key // max_cyto), int(key % max_cyto)
        union = nuc_sizes.get(nuc_id, 0) + cyto_sizes.get(cyto_id, 0) - overlap
        if union <= 0:
            continue
        iou = overlap / union
        if iou <= 0:
            continue
        prev = cyto_best_match.get(cyto_id)
        if prev is None or iou > prev[0] or (iou == prev[0] and nuc_id < prev[1]):
            cyto_best_match[cyto_id] = (iou, nuc_id)
    cyto_to_nuc = {c: n for c, (_iou, n) in cyto_best_match.items()}
    matched = len(cyto_to_nuc)
    unmatched_ids = set(cyto_sizes) - set(cyto_to_nuc)
    if keep_unmatched:
        next_id = int(nuc_present.max()) + 1
        for cyto_id in sorted(unmatched_ids):
            cyto_to_nuc[cyto_id] = next_id
            next_id += 1
    max_lut_id = max(cyto_to_nuc.values(), default=0)
    lut_dtype = np.result_type(nuc.dtype, cyto.dtype)
    if max_lut_id > np.iinfo(lut_dtype).max:
        lut_dtype = np.result_type(lut_dtype, np.min_scalar_type(max_lut_id))
    max_cyto_id = int(cyto_present.max())
    lut = np.zeros(max_cyto_id + 1, dtype=lut_dtype)
    for cyto_id, nuc_id in cyto_to_nuc.items():
        if cyto_id <= max_cyto_id:
            lut[cyto_id] = nuc_id
    return lut, {"matched": matched, "unmatched": len(unmatched_ids), "kept_unmatched": keep_unmatched}


def expand_cells(
    nuc: Any,
    cyto: Any,
    lut: np.ndarray,
    cyto_present: np.ndarray,
    weights: tuple[np.ndarray, np.ndarray, np.ndarray],
    out: Any,
    budget: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """``orchestrator.expand_cells_to_nuclei(nuclei, lut[cells])`` on the Cellpose-resolution masks, into ``out``.

    The expansion is pointwise -- a voxel takes its nucleus' id when that id is a (relabelled) cell label anywhere,
    else keeps its cell -- and both masks share the ROI box and factor, so the full-resolution expansion is this one
    upsampled. "Anywhere" is ``lut[cyto_present]``: every Cellpose-resolution voxel of the box covers at least one
    full-resolution voxel, so the label set is the same at both resolutions. ``out`` (in ``lut``'s dtype, the
    in-RAM ``cells``: ``result_type(nuclei, lut)`` is ``lut.dtype``, which already holds the nuclei dtype) may be
    ``cyto`` itself when the dtypes agree (it is then overwritten). Returns the label counts of ``out``
    (index = value) and the in-RAM audit, voxels counted at full resolution.
    """
    wz, wy, wx = weights
    present = np.zeros(int(lut.max()) + 1, dtype=bool)
    present[lut[np.asarray(cyto_present, np.int64)]] = True
    present[0] = False
    audit = {"added_background_voxels": 0, "reassigned_neighbor_voxels": 0, "unmatched_nuclear_voxels": 0}
    changed_ids: set[int] = set()
    counts = np.zeros(1, np.int64)
    w2 = wy[:, None] * wx[None, :]
    planes = ooc_masks._slab_planes(cyto, budget, 40)
    for z, c_slab in ooc_masks._slabs(cyto, planes):
        n_slab = np.asarray(nuc[z : z + c_slab.shape[0]])
        cells = lut[c_slab]
        n = n_slab.astype(np.int64, copy=False)
        matched = np.zeros(n.shape, bool)
        inside = n < present.size  # a nucleus id above every cell value is never a cell label
        matched[inside] = present[n[inside]]
        changed = matched & (n != cells)
        w = wz[z : z + c_slab.shape[0], None, None] * w2[None]
        audit["added_background_voxels"] += int(w[changed & (cells == 0)].sum())
        audit["reassigned_neighbor_voxels"] += int(w[changed & (cells > 0)].sum())
        audit["unmatched_nuclear_voxels"] += int(w[(n > 0) & ~matched].sum())
        changed_ids.update(int(i) for i in np.unique(n[changed]))
        cells[changed] = n_slab[changed]
        out[z : z + cells.shape[0]] = cells
        ooc_store.release(nuc, slice(z, z + cells.shape[0]))
        if out is not cyto:
            ooc_store.release(out, slice(z, z + cells.shape[0]))
        c = np.bincount(cells.reshape(-1).astype(np.int64, copy=False))
        if c.size > counts.size:
            c[: counts.size] += counts
            counts = c
        else:
            counts[: c.size] += c
    audit["adjusted_cells"] = len(changed_ids)
    return counts, audit


def harmonize(
    nuc: Any,
    cyto: Any,
    nuc_present: np.ndarray,
    cyto_present: np.ndarray,
    weights: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    boundary_mode: str = "none",
    keep_unmatched: bool,
    ensure_sequential: bool,
    budget: int,
    box: tuple[int, int, int, int, int, int] | None = None,
    ds_shape: tuple[int, int, int] | None = None,
    new_array: Callable[[tuple[int, ...], Any], Any],
) -> Harmonized:
    """``harmonize_nuclei_cell_masks_fast(nuclei, cells, "cell_by_nuclei", boundary_mode, ...)`` out of core.

    ``boundary_mode`` "none" gives label maps only (``cells`` is ``cyto``); "expand_cells" also writes the expanded
    cells (:func:`expand_cells`) into ``cyto`` when its dtype is the in-RAM one, else into ``new_array(shape,
    dtype)``. ``box`` / ``ds_shape`` (the ROI box and the downsampled shape; default: the box covers the volume)
    decide whether the expanded cells' value set includes the 0 outside the box. All in the in-RAM dtypes.
    """
    if boundary_mode not in BOUNDARY_MODES:
        raise OocNotSupported(f"seg_memfix ooc does not reproduce boundary mode {boundary_mode!r}")
    t0 = time.perf_counter()
    lut, info = _match_lut(nuc, cyto, nuc_present, cyto_present, weights, keep_unmatched=keep_unmatched, budget=budget)
    cells: Any = cyto
    cell_values = lut[cyto_present]  # the relabelled cells' value set
    cell_present = cyto_present
    cell_lut: np.ndarray | None = lut
    if boundary_mode == "expand_cells":
        if cyto.dtype != lut.dtype:
            cells = new_array(tuple(cyto.shape), lut.dtype)
        counts, audit = expand_cells(nuc, cyto, lut, cyto_present, weights, cells, budget)
        logger.info(f"Cell boundary expansion: {audit}")
        info["expansion"] = audit
        covers = box is None or (
            (box[0], box[2], box[4]) == (0, 0, 0) and (box[1], box[3], box[5]) == tuple(ds_shape or ())
        )
        cell_present = np.flatnonzero(counts)
        if not covers and (cell_present.size == 0 or cell_present[0] != 0):
            cell_present = np.r_[0, cell_present]
        cell_present = cell_present.astype(lut.dtype)
        cell_values = cell_present
        cell_lut = None
    nuc_lut = np.arange(int(nuc_present.max()) + 1, dtype=nuc.dtype)
    if ensure_sequential:
        labels = np.union1d(np.unique(nuc_present), np.unique(cell_values))
        labels = labels[labels > 0]
        if labels.size:
            seq_dtype = np.result_type(nuc.dtype, lut.dtype, np.int32)
            seq_lut = np.zeros(int(labels.max()) + 1, dtype=seq_dtype)
            seq_lut[labels.astype(np.int64)] = np.arange(1, labels.size + 1, dtype=seq_dtype)
            nuc_lut = seq_lut[nuc_lut]
            cell_lut = seq_lut if cell_lut is None else seq_lut[cell_lut]
            info["sequential_labels"] = int(labels.size)
    info["seconds"] = round(time.perf_counter() - t0, 3)
    logger.info(
        f"out-of-core harmonization (cell_by_nuclei, boundary {boundary_mode}): matched {info['matched']} pairs, "
        f"{info['unmatched']} unmatched cells {'kept' if keep_unmatched else 'removed'}; "
        f"{info.get('sequential_labels', '-')} sequential labels [{info['seconds']:.2f}s]"
    )
    return Harmonized(nuc_lut, cells, cell_present, cell_lut, info)


# --------------------------------------------------------------------------------------------------
# The pipeline
# --------------------------------------------------------------------------------------------------


def _flow3d_smooth(value: float | list[float]) -> list[float] | None:
    """run_cellpose_eval's normalisation of flow3D_smooth: a ZYX sigma list, or None for no smoothing."""
    if not value:
        return None
    if isinstance(value, (int, float)):
        value = [value] * 3
    if isinstance(value, list) and len(value) == 1:
        value = value * 3
    if len(value) == 3 and any(v > 0 for v in value):
        return [float(v) for v in value]
    logger.warning(f"Could not do flow smoothing with {value}; skipping flow3D_smoothing")
    return None


def _percentiles(volume: Any, percentile: tuple[float, float], plane_mask: np.ndarray | None) -> tuple[float, float]:
    from bfs2.utils.order_stats import exact_percentiles

    low, high = exact_percentiles(volume, percentile, plane_mask=plane_mask)
    return float(low), float(high)


def _segment(
    model: Any,
    inputs: ooc_net.NetInput,
    comp: Compartment,
    *,
    anisotropy: float,
    batch_size: int,
    scratch: ooc_store.Scratch,
    budget: int,
    info: dict[str, Any],
    anchor: band_run3d.Anchor | None = None,
) -> Any:
    """run_cellpose_eval(model, x, do_3D=True, ...) masks for the input ``inputs`` (a scratch memory map).

    ``anchor`` (``seg_tile_grid=anchored``): ``inputs`` is the whole volume and the masks of ``anchor.box`` come back,
    from :func:`_segment_anchored`.
    """
    import torch

    batch_size = fitted_batch_size(model, batch_size)
    if anchor is not None:
        return _segment_anchored(
            model, inputs, comp, anchor=anchor, anisotropy=anisotropy, batch_size=batch_size, scratch=scratch,
            budget=budget, info=info,
        )  # fmt: skip
    Lz, Ly, Lx, nchan = inputs.shape
    bsize = 256 if model.backbone == "sam_vitl" else 384
    t0 = time.perf_counter()
    source: ooc_net.NetInput | ooc_net.ArrayInput = inputs
    Lz_net = Lz
    if anisotropy is not None and anisotropy != 1.0:
        Lz_net = int(Lz * anisotropy * 1.0)
    if Lz_net != Lz:
        x_res = scratch.array((Lz_net, Ly, Lx, nchan), np.float32)
        ooc_net.resize_input_z(inputs, Lz_net, x_res, budget)
        source = ooc_net.ArrayInput(x_res)
        info["resize_s"] = round(time.perf_counter() - t0, 3)
    tiled = ooc_store.tiled_yf()  # explicit band I/O for yf (Windows), else a memory map
    yf_net: Any = scratch.tiled((Lz_net, Ly, Lx, 4)) if tiled else scratch.array((Lz_net, Ly, Lx, 4), np.float32)
    net_stats = ooc_net.run_3d(model.net, source, yf_net, batch_size=batch_size, bsize=bsize, budget=budget)
    info["network"] = net_stats
    del source
    if model.device.type == "cuda":  # the network's cached blocks are not needed by the mask stage
        torch.cuda.empty_cache()
    if Lz_net != Lz:
        del x_res  # its scratch file goes with this last reference, before yf at the input's z is allocated
        yf: Any = scratch.tiled((Lz, Ly, Lx, 4)) if tiled else scratch.array((Lz, Ly, Lx, 4), np.float32)
        ooc_net.resample_yf_z(yf_net, Lz, yf, budget)
        del yf_net
    else:
        yf = yf_net
    info["network_s"] = round(time.perf_counter() - t0, 3)
    sigma = _flow3d_smooth(comp.flow3D_smooth)
    t1 = time.perf_counter()
    fg = ooc_net.ForegroundCores((Lz, Ly, Lx), comp.cellprob_threshold, blockwise_dynamics.DEFAULT_BLOCK)
    if sigma is not None:
        logger.info(f"smoothing flows with ZYX sigma={sigma} (out of core)")
        info["smoothing"] = ooc_net.smooth_flows(yf, sigma, budget, foreground=fg)
    else:
        fg = ooc_net.foreground_cores(yf, comp.cellprob_threshold, blockwise_dynamics.DEFAULT_BLOCK, budget)
    info["smoothing_s"] = round(time.perf_counter() - t1, 3)
    niter = comp.niter if comp.niter else 200  # run_cellpose_eval: int(200 / 1.0) unless set
    device = model.device if model.device.type != "mps" else torch.device("cpu")
    if tiled:
        from bfs2.segmentation import ooc_tiled

        source_flows: Any = ooc_tiled.TiledFlowSource(yf)
    else:
        source_flows = blockwise_dynamics.ArrayFlowSource(yf[..., :3].transpose(3, 0, 1, 2), yf[..., 3])
    t2 = time.perf_counter()
    st: dict[str, Any] = {}
    masks = ooc_masks.compute_masks(
        source_flows,
        scratch,
        niter=niter,
        cellprob_threshold=comp.cellprob_threshold,
        min_size=comp.min_size,
        device=device,
        budget=budget,
        block=blockwise_dynamics.DEFAULT_BLOCK[0],
        foreground=fg.mask(),
        stats=st,
        yf=yf,
    )
    info["masks"] = {k: v for k, v in st.items() if k != "shape"}
    info["masks_s"] = round(time.perf_counter() - t2, 3)
    if tiled:  # the explicit band I/O of the store (yf at the input's z; with anisotropy also yf_net, already gone)
        info["tiled_yf_gb"] = {"read": round(yf.read_bytes / 2**30, 1), "written": round(yf.written_bytes / 2**30, 1)}
    del yf, source_flows
    return masks


def _segment_anchored(
    model: Any,
    inputs: ooc_net.NetInput,
    comp: Compartment,
    *,
    anchor: band_run3d.Anchor,
    anisotropy: float,
    batch_size: int,
    scratch: ooc_store.Scratch,
    budget: int,
    info: dict[str, Any],
) -> Any:
    """The anchored in-RAM evaluation (cellpose_eval._anchored_masks, 3-D) out of core: the same network engine
    reading the raw input through ``inputs`` in blocks of one tile row (and tile columns within the budget), yf and
    the masks of ``anchor.box`` on scratch."""
    import torch

    bsize = 256 if model.backbone == "sam_vitl" else 384
    t0 = time.perf_counter()
    z0, z1, y0, y1, x0, x1 = anchor.box
    plane = 4 * inputs.shape[3] * 3 + 16  # bytes per voxel of a block: input, its tile copies, yf
    cols = max(1, int(budget // max(1, plane * inputs.shape[0] * 2 * bsize * 2 * bsize)))
    st: dict[str, Any] = band_run3d._new_stats()
    yf = band_run3d.run_net_3d_anchored(
        model, inputs, anchor, batch_size=batch_size, tile_overlap=0.1, bsize=bsize, anisotropy=anisotropy,
        band_tile_rows=1, block_tile_cols=None if cols * 2 * bsize >= (x1 - x0) + 2 * bsize else cols,
        read=inputs.block, new_array=lambda shape: scratch.array(shape, np.float32), stats=st,
    )  # fmt: skip
    info["network"] = st
    if model.device.type == "cuda":
        torch.cuda.empty_cache()
    info["network_s"] = round(time.perf_counter() - t0, 3)
    sigma = _flow3d_smooth(comp.flow3D_smooth)
    t1 = time.perf_counter()
    fg = ooc_net.ForegroundCores(yf.shape[:3], comp.cellprob_threshold, blockwise_dynamics.DEFAULT_BLOCK)
    if sigma is not None:
        info["smoothing"] = ooc_net.smooth_flows(yf, sigma, budget, foreground=fg)
    else:
        fg = ooc_net.foreground_cores(yf, comp.cellprob_threshold, blockwise_dynamics.DEFAULT_BLOCK, budget)
    info["smoothing_s"] = round(time.perf_counter() - t1, 3)
    niter = comp.niter if comp.niter else 200
    device = model.device if model.device.type != "mps" else torch.device("cpu")
    t2 = time.perf_counter()
    ms: dict[str, Any] = {}
    masks = ooc_masks.compute_masks(
        blockwise_dynamics.ArrayFlowSource(yf[..., :3].transpose(3, 0, 1, 2), yf[..., 3]), scratch, niter=niter,
        cellprob_threshold=comp.cellprob_threshold, min_size=comp.min_size, device=device, budget=budget,
        block=blockwise_dynamics.DEFAULT_BLOCK[0], foreground=fg.mask(), stats=ms, yf=yf, dynamics="pixel",
        big_mask_voxels=anchor.big_mask_voxels,
    )  # fmt: skip
    info["masks"] = {k: v for k, v in ms.items() if k != "shape"}
    info["masks_s"] = round(time.perf_counter() - t2, 3)
    del yf
    return masks


def _present_labels(masks: Any, box: tuple[int, ...], ds_shape: tuple[int, int, int], budget: int) -> np.ndarray:
    counts = ooc_masks.label_counts(masks, budget)
    present = np.flatnonzero(counts)
    covers = (box[0], box[2], box[4]) == (0, 0, 0) and (box[1], box[3], box[5]) == ds_shape
    if not covers and (present.size == 0 or present[0] != 0):
        present = np.r_[0, present]
    return present.astype(masks.dtype)


def _relabel_in_place(arr: Any, lut: np.ndarray, budget: int) -> None:
    """``arr[...] = lut[arr]``, one slab of planes at a time (``lut`` in ``arr``'s dtype)."""
    for z, slab in ooc_masks._slabs(arr, ooc_masks._slab_planes(arr, budget, 12)):
        arr[z : z + slab.shape[0]] = lut[slab]


def _no_timer(name: str, **kw: Any) -> AbstractContextManager[Any]:
    return contextlib.nullcontext()


def run(
    cfg: Config,
    *,
    nuclei_path: str | Path,
    cyto_path: str | Path | None,
    models: Callable[[str], AbstractContextManager[Any]],
    roi_volume_for: Any,
    prefer_dir: str | Path | None = None,
    timer: Callable[..., AbstractContextManager[Any]] = _no_timer,
    merge_nuclei: Callable[[OocMasks], OocMasks] | None = None,
) -> tuple[OocMasks | None, OocMasks | None, dict[str, Any]]:
    """The out-of-core run; returns ``(nuclei, cells, info)`` like run_segmentation's masks.

    ``models(role)`` ("nuclei" / "cyto") is a context manager lending that compartment's Cellpose model for its
    network and mask stages only, on the device it should run on (run_segmentation borrows from its pool per
    eval the same way). ``roi_volume_for(nuclei_raw, cyto_raw, load_sibling)`` resolves the ROI detection volume
    and its extra z channels exactly as run_segmentation does (``resolve_roi_detection_volume`` with its sibling
    lookup); ``load_sibling(path)`` gives a sibling channel's downsampled scratch copy. ``timer(stage, **tags)``
    wraps each stage (run_segmentation's ``performance_timer`` stage names). ``merge_nuclei`` (seg_merge_fragments:
    ``apply_fragment_merge``) merges the full-resolution nuclei before the harmonisation, as run_segmentation does in
    RAM; the label map it returns is written into the Cellpose-resolution nuclei, which the harmonisation reads.
    """
    check_supported(cfg)
    if cfg.roi_enable:
        reason = ooc_roi.gpu_roi_unavailable()
        if reason:
            raise OocNotSupported(
                f"seg_memfix ooc reproduces detect_roi_smart's GPU path only, and {reason}: the in-RAM run would "
                "detect the ROI on the CPU (another threshold, no tissue mask). Use a CUDA device with CuPy, or "
                "drop ooc."
            )
    t_start = time.perf_counter()
    budget = ooc_store.ram_budget()
    f = cfg.downsample
    info: dict[str, Any] = {"ram_budget_gb": round(budget / 2**30, 3), "downsample": f}
    logger.info(f"out-of-core RAM budget: {budget / 2**30:.1f} GiB")
    full_shape, dtype = ooc_input.volume_info(nuclei_path)
    if full_shape[0] == 1:
        raise OocNotSupported("seg_memfix ooc segments 3-D stacks; this input has one plane")
    ds_shape = ooc_input.downsampled_shape(full_shape, f)
    cyto_shape = None
    if cfg.cell is not None and cyto_path is not None:
        cyto_shape, _ = ooc_input.volume_info(cyto_path)
        if ooc_input.downsampled_shape(cyto_shape, f) != ds_shape:
            raise OocNotSupported(
                f"seg_memfix ooc: the cell volume {cyto_shape} and the nuclei volume {full_shape} differ in shape "
                f"after {f}x downsampling (the in-RAM composite refuses that without an ROI). Drop ooc."
            )
    problems = internals_changed()
    if problems:
        raise blockwise_dynamics.CellposeInternalsChanged("seg_memfix ooc: " + "; ".join(problems))
    n_ds = int(np.prod(ds_shape))
    nchan = 2 if cfg.cell is not None else 1
    # scratch per downsampled voxel, summed over what can coexist: the raw copies (2 B each), yf at the network's
    # z (16 B x anisotropy), with anisotropy also the resized input (4 B per channel) and yf at the input's z
    # (16 B), the label volumes (4 B: uint32 once a compartment has 65,536+ seeds) and the spilled destinations
    # (8 B per foreground point; 1 B here is ~12 % foreground), with expand_cells the expanded cells when they need
    # a wider dtype than the cell labels (4 B). The ROI's sibling-channel copies (2 B each) live
    # only before yf exists. A denser foreground can need more than this estimate: every scratch file is
    # allocated when created (ooc_store), and the spill is written, not mapped, so running out of disk raises
    # ScratchSpaceError / OSError instead of crashing on a page fault.
    a = float(cfg.anisotropy or 1.0)
    resized = a != 1.0
    n_comp = (cfg.nuclei is not None) + (cfg.cell is not None)
    expand = cfg.boundary_mode == "expand_cells" and n_comp == 2 and cfg.relabel_mode != "none"
    per_voxel = (
        2 * (1 + (cyto_shape is not None)) + 16 * a + ((16 + 4 * a * nchan) if resized else 0) + 4 * n_comp + 1
        + 4 * expand
    )  # fmt: skip
    need = int(n_ds * per_voxel)
    scratch = ooc_store.Scratch.for_need(need, prefer_dir=prefer_dir)
    info["scratch_dir"] = str(scratch.directory)
    info["scratch_estimate_gb"] = round(need / 2**30, 2)

    # 1. input
    t0 = time.perf_counter()
    raw_n = scratch.array(ds_shape, dtype)
    with timer("load_nuclei_volume"):
        info["input_nuclei"] = ooc_input.read_downsampled(nuclei_path, f, raw_n)
    raw_c = None
    if cyto_shape is not None:
        _, cdtype = ooc_input.volume_info(cyto_path)  # type: ignore[arg-type]
        raw_c = scratch.array(ds_shape, cdtype)
        with timer("load_cyto_volume"):
            info["input_cyto"] = ooc_input.read_downsampled(cyto_path, f, raw_c)  # type: ignore[arg-type]
    info["load_s"] = round(time.perf_counter() - t0, 3)

    def load_sibling(path: str | Path) -> Any:
        shape, sdtype = ooc_input.volume_info(path)
        out = scratch.array(ooc_input.downsampled_shape(shape, f), sdtype)
        ooc_input.read_downsampled(path, f, out)
        return out

    # 2. ROI and 3. stretch values
    t0 = time.perf_counter()
    roi: tuple[int, int, int, int, int, int] | None = None
    mask2d = None
    if cfg.roi_enable:
        with timer("roi_detection", method=cfg.roi_method):
            with roi_time_budget(cfg.roi_timeout, cfg.skip_roi_if_slow):  # a sibling channel's read counts, as in RAM
                roi_vol, z_extra = roi_volume_for(raw_n, raw_c, load_sibling)
                roi, mask2d = ooc_roi.detect_roi(
                    roi_vol,
                    padding=cfg.roi_padding,
                    method=cfg.roi_method,
                    roi_percentile_value=cfg.roi_percentile,
                    roi_top_z_include_margin=cfg.roi_top_z_include_margin,
                    z_extra_volumes=z_extra,
                    budget=budget,
                    extend_dim_edges=cfg.roi_extend_dim_edges,
                )
            roi_vol = z_extra = None
        logger.info(f"out-of-core ROI detected: {roi}")
        if cfg.roi_viz_every_n > 0:
            logger.info(
                "ROI visualisation (PNG and binary ROI mask) skipped: seg_memfix ooc does not render it "
                "(the segmentation masks are unaffected)"
            )
    info["roi"] = list(roi) if roi is not None else None
    info["roi_s"] = round(time.perf_counter() - t0, 3)
    box = roi if roi is not None else (0, ds_shape[0], 0, ds_shape[1], 0, ds_shape[2])
    # seg_tile_grid=anchored: the whole volume is the network's input and every statistic is of the whole volume;
    # the output region is the ROI (grown by the dynamics halo, over real context beyond it, with seg_tile_grid_halo)
    anchor = None
    net_box = box
    if cfg.tile_grid == "anchored":
        halo = band_run3d.DYNAMICS_HALO if cfg.tile_grid_halo else 0
        anchor = band_run3d.Anchor(
            (0, 0, 0), band_run3d.anchored_box(box, ds_shape, cfg.anisotropy, halo), ds_shape, cfg.tile_grid_halo
        )
        net_box = (0, ds_shape[0], 0, ds_shape[1], 0, ds_shape[2])
    zs, ys, xs = slice(box[0], box[1]), slice(box[2], box[3]), slice(box[4], box[5])
    mask_cropped = mask2d[ys, xs] if (roi is not None and mask2d is not None) else None
    comp_n = cfg.nuclei
    flow_pct = cfg.nuclei_stretch.percentile

    def roi_values(raw: Any, masked: bool) -> tuple[float, float]:
        """run_segmentation's ``_stretch_percentiles(roi_subvol, p_low, p_high[, mask_cropped])``."""
        sub = raw if anchor is not None else raw[zs, ys, xs]
        msk = mask2d if anchor is not None else mask_cropped
        if masked and msk is not None and sub.shape[0] and msk.any():
            return _percentiles(sub, flow_pct, msk)
        return _percentiles(sub, flow_pct, None)

    # nuclei: ROI tissue percentiles when segmented; the plain crop's for a cell-only composite; else whole volume
    maps_n = ooc_net.ChannelMap(None)
    if cfg.nuclei_stretch.enable:
        lo_hi = roi_values(raw_n, masked=comp_n is not None) if roi is not None else _percentiles(raw_n, flow_pct, None)
        maps_n = ooc_net.ChannelMap(ooc_net.Stretch(*lo_hi))
    info["stretch_nuclei"] = [maps_n.stretch.lo, maps_n.stretch.hi] if maps_n.stretch else None
    maps_c = None
    if cfg.cell is not None and raw_c is not None:
        maps_c = ooc_net.ChannelMap(None)
        if cfg.cell.stretch.enable:  # with an ROI the cell channel takes the NUCLEI percentiles, its own without
            lo_hi = (
                roi_values(raw_c, masked=True)
                if roi is not None
                else _percentiles(raw_c, cfg.cell.stretch.percentile, None)
            )
            maps_c = ooc_net.ChannelMap(ooc_net.Stretch(*lo_hi))
        info["stretch_cell"] = [maps_c.stretch.lo, maps_c.stretch.hi] if maps_c.stretch else None

    nuclei_out = cells_out = None
    nuc_masks = cell_masks = None
    nuclei_map_after_eval = maps_n
    # 4-5. nuclei
    if comp_n is not None:
        m = maps_n
        if comp_n.normalize:
            m = m.then(ooc_net.fit_normalize99(raw_n, net_box, m, budget))
        if cfg.nuclei_stretch.enable:  # a float32 input is normalised in place: the composite then sees it
            nuclei_map_after_eval = m
        t0 = time.perf_counter()
        ni: dict[str, Any] = {}
        with models("nuclei") as nuclei_model, timer("nuclei_cellpose_inference", method=comp_n.method):
            nuc_masks = _segment(
                nuclei_model, ooc_net.NetInput([raw_n], [m], net_box), comp_n,
                anisotropy=cfg.anisotropy, batch_size=cfg.batch_size, scratch=scratch, budget=budget, info=ni,
                anchor=anchor,
            )  # fmt: skip
        ni["seconds"] = round(time.perf_counter() - t0, 3)
        info["nuclei"] = ni
    # cells: the composite (cell, nuclei) as run_segmentation builds it
    if cfg.cell is not None and raw_c is not None:
        assert maps_c is not None
        nuc_in_composite = maps_n if cfg.composite_before_nuclei_eval else nuclei_map_after_eval
        assert nuc_in_composite is not None
        c0, c1 = maps_c, nuc_in_composite
        if cfg.cell.normalize:
            c0 = c0.then(ooc_net.fit_normalize99(raw_c, net_box, c0, budget))
            c1 = c1.then(ooc_net.fit_normalize99(raw_n, net_box, c1, budget))
        t0 = time.perf_counter()
        ci: dict[str, Any] = {}
        with models("cyto") as cyto_model, timer("cyto_cellpose_inference", method=cfg.cell.method):
            cell_masks = _segment(
                cyto_model, ooc_net.NetInput([raw_c, raw_n], [c0, c1], net_box), cfg.cell,
                anisotropy=cfg.anisotropy, batch_size=cfg.batch_size, scratch=scratch, budget=budget, info=ci,
                anchor=anchor,
            )  # fmt: skip
        ci["seconds"] = round(time.perf_counter() - t0, 3)
        info["cells"] = ci
    raw_n = raw_c = None  # the scratch copies go with their last reference
    if anchor is not None:  # the masks of the output region, cut back to the ROI (as run_segmentation does)
        oz, oy, ox = anchor.box[0], anchor.box[2], anchor.box[4]
        cut = (slice(box[0] - oz, box[1] - oz), slice(box[2] - oy, box[3] - oy), slice(box[4] - ox, box[5] - ox))
        nuc_masks = nuc_masks[cut] if nuc_masks is not None else None
        cell_masks = cell_masks[cut] if cell_masks is not None else None

    # 6-7. output
    nuc_present = _present_labels(nuc_masks, box, ds_shape, budget) if nuc_masks is not None else None
    if nuc_masks is not None:
        nuclei_out = OocMasks(
            nuc_masks, full_shape=full_shape, factor=f, box=box, present=nuc_present, info=info, keep=(scratch,)
        )
        if merge_nuclei is not None:
            t0 = time.perf_counter()
            merged = merge_nuclei(nuclei_out)
            if merged is not nuclei_out and merged.lut is not None:
                # A merge only relabels, and every Cellpose-resolution voxel stands for whole full-resolution ones,
                # so the merged nuclei at Cellpose resolution are the label map applied to them.
                _relabel_in_place(nuc_masks, merged.lut, budget)
                nuc_present = _present_labels(nuc_masks, box, ds_shape, budget)
                nuclei_out = OocMasks(
                    nuc_masks, full_shape=full_shape, factor=f, box=box, present=nuc_present, info=info,
                    keep=(scratch,),
                )  # fmt: skip
            info["fragment_merge_s"] = round(time.perf_counter() - t0, 3)
    if cell_masks is not None:
        assert cyto_shape is not None
        cyto_full = cyto_shape
        cell_present = _present_labels(cell_masks, box, ooc_input.downsampled_shape(cyto_full, f), budget)
        cells_out = OocMasks(
            cell_masks, full_shape=cyto_full, factor=f, box=box, present=cell_present, info=info, keep=(scratch,)
        )
        if nuclei_out is not None and cfg.relabel_mode != "none":
            if cyto_full != full_shape:
                logger.warning(f"Shape mismatch: cyto {cyto_full} vs nuclei {full_shape}. Skipping mask harmonization.")
            else:
                weights = (
                    _axis_weights(full_shape[0], f, box[0], box[1]),
                    _axis_weights(full_shape[1], f, box[2], box[3]),
                    _axis_weights(full_shape[2], f, box[4], box[5]),
                )
                with timer("mask_harmonization", mode=cfg.relabel_mode):
                    h = harmonize(
                        nuc_masks, cell_masks, nuc_present, cell_present, weights,  # type: ignore[arg-type]
                        boundary_mode=cfg.boundary_mode, keep_unmatched=cfg.keep_unmatched,
                        ensure_sequential=cfg.ensure_sequential, budget=budget, box=box, ds_shape=ds_shape,
                        new_array=scratch.array,
                    )  # fmt: skip
                info["harmonize"] = h.info
                nuclei_out = OocMasks(
                    nuc_masks, full_shape=full_shape, factor=f, box=box, present=nuc_present,
                    lut=h.nuc_lut, info=info, keep=(scratch,),
                )  # fmt: skip
                cells_out = OocMasks(
                    h.cells, full_shape=cyto_full, factor=f, box=box, present=h.cell_present,
                    lut=h.cell_lut, info=info, keep=(scratch,),
                )  # fmt: skip
    info["scratch_allocated_gb"] = round(scratch.allocated / 2**30, 3)
    info["windows_scratch"] = ooc_store.windows_stats()
    info["seconds"] = round(time.perf_counter() - t_start, 3)
    info["n_nuclei"] = int(nuclei_out.max()) if nuclei_out is not None else None
    info["n_cells"] = int(cells_out.max()) if cells_out is not None else None
    logger.info(
        f"out-of-core segmentation done in {info['seconds']:.1f}s: nuclei {info['n_nuclei']}, cells {info['n_cells']}, "
        f"scratch {info['scratch_allocated_gb']:.1f} GiB, RAM budget {info['ram_budget_gb']:.1f} GiB"
    )
    return nuclei_out, cells_out, info


__all__ = ["Compartment", "Config", "OocMasks", "OocNotSupported", "Stretch", "check_supported", "run"]
