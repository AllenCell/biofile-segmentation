"""
Nellie organelle segmentation adapter for BFS2.

Runs Nellie on one timepoint and writes BFS-convention masks:

* ``<stem>_nellie_organelle_masks.tif`` — organelle instance labels
  (``segmented/<input>_nellie_organelle/<scene>/``);
* ``<stem>_nellie_branch_masks.tif`` — branch skeleton labels
  (``segmented/<input>_nellie_branch/<scene>/``);
* with ``extract_features``: Nellie's organelle / branch / image feature
  tables, ``<stem>_nellie_features_<level>.csv`` in the organelle folder.

Nellie pipeline steps (the same ones, with the same defaults, the napari
plugin runs):
    1. FileInfo/ImInfo - metadata + a memory-mapped OME-TIFF input
    2. Filter   - Frangi multi-scale filtering
    3. Label    - adaptive threshold -> organelle instance labels
    4. Network  - skeletonize -> branch labels
    5. Markers + Hierarchy - feature extraction (optional; Hierarchy reads the
       distance map Markers writes)

Tracking over time is NOT Nellie's: its whole-series tracking memory-maps every
intermediate for the entire series and crashes on the GPU in 1.0.4, so
:mod:`bfs2.segmentation.structure_tracking` links these per-timepoint masks
instead. Nellie's motility features therefore stay off.

Nellie memory-maps its input, so the timepoint is written once, uncompressed,
straight to the path Nellie maps — no staged copy for Nellie to re-save.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import re
import tempfile
import traceback
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import tifffile

from bfs2.segmentation.structure_segmentation import NELLIE_FEATURE_LEVELS, objects_to_drop
from bfs2.utils.path_utils import win_safe_path
from bfs2.utils.tiff_writer import imwrite as tiff_imwrite
from bfs2.utils.tiff_writer import narrow_label_dtype

logger = logging.getLogger(__name__)


_TP_RE = re.compile(r"_T(\d+)")
# Matrix elements per chunk of the convex-hull test (128 MB of float64).
_HULL_CHUNK_ELEMENTS = 1 << 24


def _coords_in_hull(gridcoords: np.ndarray, hull_equations: np.ndarray, tolerance: float, *, xp=np) -> np.ndarray:
    """skimage's ``_check_coords_in_hull`` as chunked matrix products: the same test, the same result.

    skimage loops in Python over every hull facet, taking a 1-D dot product over every
    voxel of the object's bounding box each time. Nellie calls it once per organelle
    (organelle solidity), and on Tom20 at the tuned max radius that loop was ~20 s of a
    ~33 s timepoint. As one matrix product per chunk it is ~2.6x faster on the CPU and
    ~50x on the GPU (3.6 ms against ~180 ms per organelle), with identical results.
    """
    ndim, n = gridcoords.shape
    a = xp.asarray(hull_equations[:, :ndim])
    b = xp.asarray(hull_equations[:, ndim:])
    coords = xp.asarray(gridcoords)
    inside = xp.empty(n, dtype=bool)
    step = max(1, _HULL_CHUNK_ELEMENTS // max(1, a.shape[0]))
    for start in range(0, n, step):
        inside[start : start + step] = ((a @ coords[:, start : start + step]) + b < tolerance).all(axis=0)
    return inside if xp is np else xp.asnumpy(inside)


@contextlib.contextmanager
def _fast_convex_hull(device: str):
    """Swap skimage's convex-hull test for :func:`_coords_in_hull` while Nellie's feature step runs."""
    import skimage.morphology.convex_hull as convex_hull

    from bfs2.utils.xp import HAS_CUPY, get_array_module

    xp = get_array_module("gpu") if HAS_CUPY and device != "cpu" else np

    def check(gridcoords, hull_equations, tolerance):
        if xp is not np:
            try:
                return _coords_in_hull(gridcoords, hull_equations, tolerance, xp=xp)
            except Exception as e:  # noqa: BLE001 - a full GPU (out of memory) computes this organelle on the CPU
                logger.debug("GPU convex-hull test fell back to the CPU: %s", e)
        return _coords_in_hull(gridcoords, hull_equations, tolerance)

    original = convex_hull._check_coords_in_hull
    convex_hull._check_coords_in_hull = check
    try:
        yield
    finally:
        convex_hull._check_coords_in_hull = original


def _read_volume(path: Path) -> np.ndarray:
    """One timepoint as ZYX (or YX), singleton leading axes dropped."""
    arr = np.asarray(tifffile.imread(str(path)))
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim not in (2, 3):
        raise ValueError(f"Nellie input {path} has shape {arr.shape}; expected one ZYX or YX timepoint per file")
    return arr


def _resolve_dim_res(
    first: Path,
    ndim: int,
    voxel_xy_um: float | None,
    voxel_z_um: float | None,
    time_increment_s: float | None,
    temp_dir: Path,
) -> dict[str, float | None]:
    """Voxel sizes from the params, else from the file's own metadata (as Nellie reads it)."""
    dim_res: dict[str, float | None] = {"X": voxel_xy_um, "Y": voxel_xy_um, "Z": voxel_z_um, "T": time_increment_s}
    needed = ("X", "Y", "Z") if ndim == 3 else ("X", "Y")
    if any(dim_res[k] is None for k in needed):
        from nellie.im_info.verifier import FileInfo

        probe = FileInfo(str(first), output_dir=str(temp_dir / "probe"), output_naming="stable")
        try:
            probe.find_metadata()
            probe.load_metadata()
        except Exception as e:  # noqa: BLE001 - fall through to the actionable error below
            logger.debug("Nellie could not read metadata from %s: %s", first, e)
        for k in needed:
            if dim_res[k] is None:
                dim_res[k] = (getattr(probe, "dim_res", None) or {}).get(k)
    missing = [k for k in needed if not dim_res[k]]
    if missing:
        raise ValueError(
            f"Nellie needs the physical voxel size, but {first.name} has none for {missing}. "
            "Set voxel_xy_um and voxel_z_um in the project parameters (Load Data fills them from the raw file)."
        )
    if dim_res["T"] is None:
        dim_res["T"] = 1.0  # Nellie divides by it for velocities; 1 = per frame
    return dim_res


def _write_nellie_input(sources: Sequence[Path], dest: Path, dim_res: dict[str, float | None]) -> tuple[int, ...]:
    """Stream ``sources`` (one timepoint each) into the uncompressed OME-TIFF Nellie memory-maps."""
    first = _read_volume(sources[0])
    shape = (len(sources), *first.shape)
    axes = "TZYX" if first.ndim == 3 else "TYX"

    def planes() -> Iterator[np.ndarray]:
        for i, src in enumerate(sources):
            vol = first if i == 0 else _read_volume(src)
            if vol.shape != first.shape or vol.dtype != first.dtype:
                raise ValueError(
                    f"Nellie time series must share shape/dtype: {src.name} is {vol.shape} {vol.dtype}, "
                    f"{sources[0].name} is {first.shape} {first.dtype}"
                )
            yield from (vol if vol.ndim == 3 else [vol])

    metadata: dict[str, object] = {
        "axes": axes,
        "PhysicalSizeX": float(dim_res["X"]),  # type: ignore[arg-type]
        "PhysicalSizeXUnit": "µm",
        "PhysicalSizeY": float(dim_res["Y"]),  # type: ignore[arg-type]
        "PhysicalSizeYUnit": "µm",
        "TimeIncrement": float(dim_res["T"]),  # type: ignore[arg-type]
        "TimeIncrementUnit": "s",
    }
    if axes == "TZYX":
        metadata["PhysicalSizeZ"] = float(dim_res["Z"])  # type: ignore[arg-type]
        metadata["PhysicalSizeZUnit"] = "µm"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        win_safe_path(dest),
        planes(),
        shape=shape,
        dtype=first.dtype,
        bigtiff=True,
        ome=True,
        photometric="minisblack",
        metadata=metadata,
    )
    return shape


def run_nellie_segmentation(
    intensity_tiff_path: Path,
    organelle_output_dir: Path,
    branch_output_dir: Path,
    *,
    extract_features: bool = False,
    voxel_xy_um: float | None = None,
    voxel_z_um: float | None = None,
    time_increment_s: float | None = None,
    device: Literal["auto", "cpu", "gpu", "cuda"] = "auto",
    low_memory: bool = False,
    max_chunk_voxels: int = int(1e6),
    filter_remove_edges: bool = False,
    filter_min_radius_um: float = 0.25,
    filter_max_radius_um: float = 1.75,
    filter_alpha_sq: float = 0.5,
    filter_beta_sq: float = 0.5,
    filter_frob_thresh: float | None = None,
    filter_frob_thresh_division: float = 4.0,
    filter_max_threshold_samples: int = int(1e6),
    label_threshold: float | None = None,
    label_otsu_thresh_intensity: bool = False,
    label_chunk_z: int | None = None,
    label_flush_interval: int = 1,
    label_min_radius_um: float = 0.25,
    label_threshold_sampling_pixels: int = 1_000_000,
    label_histogram_nbins: int = 256,
    network_min_radius_um: float = 0.20,
    network_max_radius_um: float = 1.0,
    min_volume_um3: float = 0.1,
    inside: np.ndarray | None = None,
) -> dict[str, list[Path]]:
    """Run Nellie on one timepoint file.

    Returns
    -------
    dict[str, list[Path]]
        ``organelle`` / ``branch``: the mask written for this timepoint;
        ``features``: Nellie's CSV tables (``extract_features``).
    """
    from nellie.im_info.verifier import FileInfo, ImInfo
    from nellie.segmentation.filtering import Filter
    from nellie.segmentation.labelling import Label
    from nellie.segmentation.networking import Network

    src = Path(intensity_tiff_path)
    if not src.exists():
        raise FileNotFoundError(
            f"Input TIFF not found: {src}. Provide an existing .tif/.tiff produced by preprocessing."
        )
    organelle_output_dir = Path(organelle_output_dir)
    branch_output_dir = Path(branch_output_dir)
    organelle_output_dir.mkdir(parents=True, exist_ok=True)
    branch_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting Nellie: %s (features=%s)", src, extract_features)
    logger.info(
        "Nellie tuning: device=%s, low_memory=%s, max_chunk_voxels=%s, "
        "filter(remove_edges=%s, min_radius_um=%s, max_radius_um=%s, alpha_sq=%s, beta_sq=%s, "
        "frob_thresh=%s, frob_thresh_division=%s, max_threshold_samples=%s), "
        "label(threshold=%s, otsu_thresh_intensity=%s, chunk_z=%s, flush_interval=%s, "
        "min_radius_um=%s, threshold_sampling_pixels=%s, histogram_nbins=%s), "
        "network(min_radius_um=%s, max_radius_um=%s)",
        device,
        low_memory,
        max_chunk_voxels,
        filter_remove_edges,
        filter_min_radius_um,
        filter_max_radius_um,
        filter_alpha_sq,
        filter_beta_sq,
        filter_frob_thresh,
        filter_frob_thresh_division,
        filter_max_threshold_samples,
        label_threshold,
        label_otsu_thresh_intensity,
        label_chunk_z,
        label_flush_interval,
        label_min_radius_um,
        label_threshold_sampling_pixels,
        label_histogram_nbins,
        network_min_radius_um,
        network_max_radius_um,
    )

    outputs: dict[str, list[Path]] = {"organelle": [], "branch": [], "features": []}
    with tempfile.TemporaryDirectory(prefix="bfs2_nellie_", ignore_cleanup_errors=True) as temp_work_dir_str:
        # Nellie memory-maps every working file. Release them before the temp dir goes, also when
        # a step raises: Windows cannot delete a mapped file, and each failure would leave GBs.
        labeller = networker = im_info = file_info = None
        try:
            temp_work_dir = Path(temp_work_dir_str)
            ndim = _read_volume(src).ndim
            dim_res = _resolve_dim_res(src, ndim, voxel_xy_um, voxel_z_um, time_increment_s, temp_work_dir)

            # FileInfo only names Nellie's working files here: the axes and voxel sizes
            # are already known, and the input is written straight to ome_output_path,
            # so ImInfo maps it instead of re-saving a second copy.
            file_info = FileInfo(str(src), output_dir=str(temp_work_dir), output_naming="stable")
            file_info.axes = "TZYX" if ndim == 3 else "TYX"
            file_info.dim_res = dim_res
            file_info.ch = 0
            file_info.t_start = file_info.t_end = 0
            file_info.good_axes = file_info.good_dims = True
            file_info._get_output_path()
            shape = _write_nellie_input([src], Path(file_info.ome_output_path), dim_res)
            logger.info("Nellie input: %s %s, voxel sizes %s", file_info.ome_output_path, shape, dim_res)
            im_info = ImInfo(file_info)

            Filter(
                im_info,
                remove_edges=filter_remove_edges,
                min_radius_um=filter_min_radius_um,
                max_radius_um=filter_max_radius_um,
                alpha_sq=filter_alpha_sq,
                beta_sq=filter_beta_sq,
                frob_thresh=filter_frob_thresh,
                frob_thresh_division=filter_frob_thresh_division,
                device=device,
                low_memory=low_memory,
                max_chunk_voxels=max_chunk_voxels,
                max_threshold_samples=filter_max_threshold_samples,
            ).run()
            labeller = Label(
                im_info,
                threshold=label_threshold,
                otsu_thresh_intensity=label_otsu_thresh_intensity,
                chunk_z=label_chunk_z,
                flush_interval=label_flush_interval,
                min_radius_um=label_min_radius_um,
                threshold_sampling_pixels=label_threshold_sampling_pixels,
                histogram_nbins=label_histogram_nbins,
                device=device,
                low_memory=low_memory,
                max_chunk_voxels=max_chunk_voxels,
            )
            labeller.run()

            # The volume floor and the debris filter act on the organelles BEFORE Nellie's network and
            # feature steps, so branches, skeletons and every Nellie feature come from the kept objects
            # only. Nellie's own min radius runs before its final boundary smoothing, which shrinks
            # objects, so specks under it survive to here. The kept labels are renumbered 1..N: Nellie's
            # feature step indexes objects by consecutive label and fails on gaps. A volume floor needs a
            # Z thickness, so a YX image is not filtered (an area is not a volume).
            axes = "ZYX" if ndim == 3 else "YX"
            voxel_um3 = float(dim_res["X"]) * float(dim_res["Y"]) * float(dim_res["Z"] or 0) if ndim == 3 else 0.0  # type: ignore[arg-type]
            min_voxels = int(np.ceil(min_volume_um3 / voxel_um3)) if min_volume_um3 > 0 and voxel_um3 > 0 else 0
            if min_volume_um3 > 0 and ndim != 3:
                logger.info("Nellie volume floor (%s um3) not applied to the 2-D image %s", min_volume_um3, src.name)
            if inside is not None and inside.shape != tuple(shape[1:]):
                logger.warning(
                    "Nellie debris filter skipped for %s: compartment mask %s vs image %s",
                    src.name,
                    inside.shape,
                    shape[1:],
                )
                inside = None
            stack = labeller.instance_label_memmap
            organelles = np.asarray(stack).reshape(shape[1:])
            drop = objects_to_drop(organelles, min_voxels, inside)
            if drop.any():
                renumber = np.zeros(drop.size, dtype=organelles.dtype)
                kept = np.flatnonzero(~drop)[1:]  # label 0 is never dropped and stays 0
                renumber[kept] = np.arange(1, kept.size + 1, dtype=organelles.dtype)
                stack[...] = renumber[organelles].reshape(stack.shape)
                if hasattr(stack, "flush"):
                    stack.flush()
                logger.info(
                    "Nellie organelle: dropped %d object(s) (under %s um3%s) before networking and features",
                    int(drop.sum()),
                    min_volume_um3,
                    ", or outside the compartment masks" if inside is not None else "",
                )
            del organelles

            networker = Network(
                im_info,
                min_radius_um=network_min_radius_um,
                max_radius_um=network_max_radius_um,
                device=device,
                low_memory=low_memory,
                max_chunk_voxels=max_chunk_voxels,
            )
            networker.run()

            # Organelles are already filtered. A branch belongs to a kept organelle but can itself be under
            # the floor: it leaves the saved branch mask, and its row leaves Nellie's branch table below
            # (renumbering branches would desynchronise them from Nellie's skeleton and node arrays).
            dropped: dict[str, np.ndarray] = {}
            for kind, stack, out_dir in (
                ("organelle", labeller.instance_label_memmap, organelle_output_dir),
                ("branch", networker.skel_relabelled_memmap, branch_output_dir),
            ):
                path = out_dir / f"{src.stem}_nellie_{kind}_masks.tif"
                labels = np.asarray(stack).reshape(shape[1:])
                if kind == "branch":
                    drop = objects_to_drop(labels, min_voxels)
                    dropped[kind] = np.flatnonzero(drop)
                    if drop.any():
                        labels = np.where(drop[labels], 0, labels)
                        logger.info("Nellie branch: dropped %d object(s) under %s um3", int(drop.sum()), min_volume_um3)
                tiff_imwrite(win_safe_path(path), narrow_label_dtype(labels), metadata={"axes": axes})
                outputs[kind].append(path)

            if extract_features:
                from nellie.feature_extraction.hierarchical import Hierarchy
                from nellie.segmentation.mocap_marking import Markers

                # Hierarchy reads the distance map Markers writes; without it it cannot open im_distance.
                Markers(im_info, device=device, low_memory=low_memory, max_chunk_voxels=max_chunk_voxels).run()
                with _fast_convex_hull(device):
                    Hierarchy(im_info, device=device, low_memory=low_memory, enable_motility=False).run()
                tp = int(m.group(1)) if (m := _TP_RE.search(src.stem)) else 0
                for level in NELLIE_FEATURE_LEVELS:
                    src_csv = Path(im_info.pipeline_paths[f"features_{level}"])
                    if not src_csv.exists():
                        continue
                    df = pd.read_csv(src_csv)
                    # Rows of the objects the floor / debris filter removed from the saved masks.
                    gone = dropped.get({"organelles": "organelle", "branches": "branch"}.get(level, ""))
                    if gone is not None and gone.size and "label" in df.columns:
                        df = df[~df["label"].astype(int).isin(gone)]
                    df.insert(0, "timepoint", tp)
                    out = organelle_output_dir / f"{src.stem}_nellie_features_{level}.csv"
                    df.to_csv(win_safe_path(out), index=False, lineterminator="\n")
                    outputs["features"].append(out)

        except BaseException as exc:
            # The failing step's frame (e.g. Label.run) holds the object and its memmaps
            # for as long as the traceback lives -- past this directory's cleanup. Clear
            # the finished frames' locals; the error and its line numbers survive.
            traceback.clear_frames(exc.__traceback__)
            raise
        finally:
            del labeller, networker, im_info, file_info
            gc.collect()

    logger.info("Nellie complete: %s (%d feature table(s))", src.name, len(outputs["features"]))
    return outputs
