"""Batched structure segmentation (Nellie / MegaSeg) for BFS2.

Runs structure segmentation for one or more **real FL channels** over all
timepoints in a scene, writing masks that follow the BFS segmentation
convention — co-located with the nuclei/cell masks in the same scene folder,
named ``<scene>_C<flch>_T<tp>_<method>_masks.tif``.

MegaSeg inference uses a multi-GPU predictor pool with round-robin device
scheduling (the same pattern as label-free and Cellpose), so it scales across
all selected GPUs instead of pinning to one device.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CHANNEL_RE = re.compile(r"(?<![A-Za-z])C(\d+)")


def structure_mask_filename(input_stem: str, method: str) -> str:
    """Build a structure-mask filename following the BFS segmentation convention.

    The real FL input channel (and timepoint) are already encoded in
    ``input_stem`` (e.g. ``Scene01_C2_T0001``); we only append the method
    suffix so the mask co-locates with the nuclei/cell masks::

        Scene01_C2_T0001  ->  Scene01_C2_T0001_megaseg_masks.tif
    """
    return f"{input_stem}_{method}_masks.tif"


def _resolve_torch_device(device: str | int) -> str:
    """Map BFS device strings ('auto'/'gpu'/'cuda'/'cpu'/int) to a torch device string.

    Torch is imported lazily and falls back to ``"cpu"`` when unavailable, so this
    helper (and the modules importing it) stay usable in torch-free environments.
    """
    if isinstance(device, int):
        try:
            import torch

            return f"cuda:{device}" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    dev = (device or "auto").strip().lower()
    if dev == "cpu":
        return "cpu"
    if dev in ("auto", "gpu", "cuda"):
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    # Already a concrete spec like "cuda:1".
    return device


def _channel_files(structure_dir: Path, channel: int) -> list[Path]:
    """All TIFFs in ``structure_dir`` whose channel marker equals ``channel``."""
    out = []
    for f in sorted(structure_dir.glob("*.tif")) + sorted(structure_dir.glob("*.tiff")):
        m = _CHANNEL_RE.search(f.name)
        if m and int(m.group(1)) == channel:
            out.append(f)
    return out


def _nellie_kwargs_from_params(params: dict) -> dict:
    """Resolve Nellie runtime kwargs from the persisted params dict."""

    def _f(key, default=None):
        v = params.get(key)
        if v in (None, ""):
            return default
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    def _i(key, default=None):
        v = params.get(key)
        if v in (None, ""):
            return default
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return default

    def _b(key, default=False):
        return str(params.get(key, default)).strip().lower() in ("true", "1", "yes", "on")

    voxel_xy = _f("voxel_xy_um") or _f("pixel_size_xy") or _f("voxel_size_xy_um")
    voxel_z = _f("voxel_z_um") or _f("pixel_size_z") or _f("voxel_size_z_um")
    device = str(params.get("seg_nellie_device", "auto") or "auto").strip().lower()
    if device not in ("auto", "cpu", "gpu", "cuda"):
        device = "auto"
    return {
        "label_level": str(params.get("seg_nellie_label_level", "organelle") or "organelle"),
        "voxel_xy_um": voxel_xy,
        "voxel_z_um": voxel_z,
        "device": device,
        "low_memory": _b("seg_nellie_low_memory", False),
        "max_chunk_voxels": _i("seg_nellie_max_chunk_voxels", int(1e6)) or int(1e6),
        "filter_remove_edges": _b("seg_nellie_filter_remove_edges", False),
        "filter_min_radius_um": _f("seg_nellie_filter_min_radius_um", 0.25) or 0.25,
        "filter_max_radius_um": _f("seg_nellie_filter_max_radius_um", 1.0) or 1.0,
        "filter_alpha_sq": _f("seg_nellie_filter_alpha_sq", 0.5) or 0.5,
        "filter_beta_sq": _f("seg_nellie_filter_beta_sq", 0.5) or 0.5,
        "filter_frob_thresh": _f("seg_nellie_filter_frob_thresh"),
        "filter_frob_thresh_division": _f("seg_nellie_filter_frob_thresh_division", 2.0) or 2.0,
        "filter_max_threshold_samples": _i("seg_nellie_filter_max_threshold_samples", int(1e6)) or int(1e6),
        "label_threshold": _f("seg_nellie_label_threshold"),
        "label_otsu_thresh_intensity": _b("seg_nellie_label_otsu_thresh_intensity", False),
        "label_chunk_z": _i("seg_nellie_label_chunk_z"),
        "label_flush_interval": _i("seg_nellie_label_flush_interval", 1) or 1,
        "label_min_radius_um": _f("seg_nellie_label_min_radius_um", 0.25) or 0.25,
        "label_threshold_sampling_pixels": _i("seg_nellie_label_threshold_sampling_pixels", 1_000_000) or 1_000_000,
        "label_histogram_nbins": _i("seg_nellie_label_histogram_nbins", 256) or 256,
        "network_min_radius_um": _f("seg_nellie_network_min_radius_um", 0.20) or 0.20,
        "network_max_radius_um": _f("seg_nellie_network_max_radius_um", 1.0) or 1.0,
    }


def channel_name_maps(params: dict) -> tuple[dict[int, str], dict[str, int]]:
    """Build ``{index: name}`` and ``{name_lower: index}`` from the params dict.

    Names come from ``ch<i>_name`` for the real channels (``channel_count``),
    plus any label-free virtual channels.
    """
    idx_to_name: dict[int, str] = {}
    try:
        n = int(params.get("channel_count", 0) or 0)
    except (TypeError, ValueError):
        n = 0
    for i in range(max(0, n)):
        nm = str(params.get(f"ch{i}_name", "") or "").strip()
        idx_to_name[i] = nm or f"C{i}"
    for key, default_name in (("lf_nuclei_channel_index", "LF Nuclei"), ("lf_cell_channel_index", "LF Cell")):
        v = params.get(key)
        if v not in (None, ""):
            try:
                idx_to_name.setdefault(int(v), default_name)
            except (TypeError, ValueError):
                continue
    name_to_idx = {nm.strip().lower(): i for i, nm in idx_to_name.items()}
    return idx_to_name, name_to_idx


def parse_structure_channels(params: dict) -> list[int]:
    """Parse the selected structure FL channels (multiselect) to channel indices.

    Accepts ``seg_structure_channels`` as channel **names** (the UI stores names),
    bare indices, a bracketed/quoted list, or a Python list; falls back to the
    legacy single ``seg_structure_channel_index``. Names are resolved via
    :func:`channel_name_maps`; a ``"... (C<idx>)"`` suffix (used to disambiguate
    duplicate names) is also honored.
    """
    raw = params.get("seg_structure_channels")
    if raw in (None, ""):
        raw = params.get("seg_structure_channel_index", "")
    if isinstance(raw, (list, tuple)):
        tokens = [str(x) for x in raw]
    else:
        tokens = str(raw).strip().strip("[]").split(",")

    _, name_to_idx = channel_name_maps(params)
    channels: list[int] = []
    for tok in tokens:
        tok = tok.strip().strip("'\"")
        if not tok:
            continue
        ch: int | None = None
        if re.fullmatch(r"-?\d+", tok):
            ch = int(tok)
        else:
            m = re.search(r"\(C(\d+)\)\s*$", tok)  # disambiguated "Name (C2)"
            if m:
                ch = int(m.group(1))
            else:
                ch = name_to_idx.get(tok.lower())
        if ch is not None and ch not in channels:
            channels.append(ch)
    return channels


def run_structure_segmentation_batch(
    structure_input_dir: Path,
    output_dir: Path,
    method: str,
    channels: list[int],
    params: dict,
    *,
    gpu_devices: list[int] | None = None,
    slots_per_device: int = 1,
    use_gpu: bool = True,
    megaseg_model_path: str | Path = "models/megaseg",
    megaseg_pool: dict[int, Any] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run structure segmentation for ``channels`` over all timepoints in a scene.

    Masks are written into ``output_dir`` (the nuclei/cell scene folder) as
    ``<input_stem>_<method>_masks.tif``.

    Returns a summary dict with ``processed``, ``failed`` and ``mask_paths``.
    """
    structure_input_dir = Path(structure_input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    method = method.strip().lower()

    # Enumerate (channel, file) work items.
    work: list[tuple[int, Path]] = []
    for ch in channels:
        files = _channel_files(structure_input_dir, ch)
        if not files:
            logger.warning("Structure seg: no files for channel C%s in %s", ch, structure_input_dir)
            continue
        for f in files:
            work.append((ch, f))

    if not work:
        logger.warning(
            "Structure segmentation: no input files found for channels %s in %s", channels, structure_input_dir
        )
        return {"processed": 0, "failed": 0, "mask_paths": []}

    mask_paths: list[Path] = []
    failed = 0

    if method == "megaseg":
        from bfs2.segmentation.megaseg_prediction import (
            borrow_megaseg_model,
            close_megaseg_pool,
            preload_megaseg_models,
            return_megaseg_model,
            run_megaseg_segmentation,
        )
        from bfs2.utils.gpu_scheduler import GPUDeviceScheduler, resolve_gpu_devices

        devices = resolve_gpu_devices(gpu_devices if gpu_devices is not None else "auto", fallback=0, use_gpu=use_gpu)
        threshold = float(params.get("megaseg_threshold", 0.5) or 0.5)
        overlap = float(params.get("megaseg_overlap", 0.25) or 0.25)
        sw_batch = int(params.get("megaseg_sw_batch_size", 1) or 1)
        roi_raw = str(params.get("megaseg_roi_size", "") or "").strip()
        roi = [int(x) for x in re.split(r"[ ,]+", roi_raw) if x] if roi_raw else None

        owns_pool = megaseg_pool is None
        pool = megaseg_pool
        scheduler = GPUDeviceScheduler(
            devices=devices, slots_per_device=slots_per_device, use_gpu=use_gpu, label="megaseg"
        )
        try:
            if pool is None:
                pool = preload_megaseg_models(
                    megaseg_model_path,
                    devices if use_gpu else None,
                    slots_per_device=slots_per_device,
                    threshold=threshold,
                    overlap=overlap,
                    sw_batch_size=sw_batch,
                    roi_size_override=roi,
                    use_amp=use_gpu,
                )

            def _run_one(idx_item: tuple[int, tuple[int, Path]]):
                idx, (ch, f) = idx_item
                dev = scheduler.next_device() if use_gpu else None
                with scheduler.acquire(dev):
                    predictor = borrow_megaseg_model(pool, dev)
                    if predictor is None:
                        raise RuntimeError(f"Could not borrow MegaSeg predictor for device {dev}")
                    try:
                        res = run_megaseg_segmentation(
                            intensity_tiff_path=f,
                            output_dir=output_dir,
                            model_path=megaseg_model_path,
                            threshold=threshold,
                            predictor=predictor,
                        )
                    finally:
                        return_megaseg_model(pool, predictor)
                return res["structure"]

            n_workers = max(1, len(devices) * max(1, slots_per_device)) if use_gpu else 1
            if n_workers > 1 and len(work) > 1:
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    futures = {ex.submit(_run_one, (i, item)): item for i, item in enumerate(work)}
                    done = 0
                    for fut in as_completed(futures):
                        ch, f = futures[fut]
                        try:
                            mask_paths.append(fut.result())
                        except Exception as e:
                            failed += 1
                            logger.error("MegaSeg failed for %s (C%s): %s", f.name, ch, e)
                        done += 1
                        if progress_callback:
                            progress_callback(done, len(work), f"megaseg {done}/{len(work)}")
            else:
                for i, item in enumerate(work):
                    ch, f = item
                    try:
                        mask_paths.append(_run_one((i, item)))
                    except Exception as e:
                        failed += 1
                        logger.error("MegaSeg failed for %s (C%s): %s", f.name, ch, e)
                    if progress_callback:
                        progress_callback(i + 1, len(work), f"megaseg {i + 1}/{len(work)}")
        finally:
            if owns_pool:
                close_megaseg_pool(pool)

    elif method == "nellie":
        from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation

        nkw = _nellie_kwargs_from_params(params)
        devices = list(gpu_devices) if gpu_devices else []
        for i, (ch, f) in enumerate(work):
            # Round-robin a device hint for Nellie's internal GPU use.
            dev_hint = nkw["device"]
            if dev_hint in ("auto", "gpu", "cuda") and use_gpu and devices:
                dev_hint = "gpu"  # Nellie selects the active CUDA device internally
            try:
                res = run_nellie_segmentation(intensity_tiff_path=f, output_dir=output_dir, **nkw)
                mask_paths.append(res.get("masks", res.get("selected")))
            except Exception as e:
                failed += 1
                logger.warning("Nellie failed for %s (C%s): %s", f.name, ch, e)
            if progress_callback:
                progress_callback(i + 1, len(work), f"nellie {i + 1}/{len(work)}")
    else:
        raise ValueError(f"Unknown structure segmentation method: {method!r} (expected 'nellie' or 'megaseg')")

    logger.info(
        "Structure segmentation (%s) complete: %s mask(s) written, %s failed, into %s",
        method,
        len(mask_paths),
        failed,
        output_dir,
    )
    return {"processed": len(mask_paths), "failed": failed, "mask_paths": mask_paths}
