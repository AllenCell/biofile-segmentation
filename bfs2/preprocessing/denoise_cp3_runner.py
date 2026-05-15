import argparse
import gc
import re
import sys
import traceback
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from tifffile import imread, imwrite

try:
    import psutil  # optional, for memory logging
    _PSUTIL = True
except Exception:
    _PSUTIL = False


def main():
    ap = argparse.ArgumentParser(description="CP3 denoise runner")
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["dynamic", "constant"], required=True)
    ap.add_argument("--channels", required=True)  # "0" or "0,1" or "all"
    ap.add_argument("--max_workers", type=int, default=4)
    ap.add_argument("--file_workers", type=int, default=2)
    ap.add_argument("--save_raw", action="store_true")
    ap.add_argument("--tp_start", type=int, default=None)
    ap.add_argument("--tp_end", type=int, default=None)
    # dynamic
    ap.add_argument("--norm", default="percentile")
    ap.add_argument("--p_low", type=float, default=1.0)
    ap.add_argument("--p_high", type=float, default=99.0)
    # constant
    ap.add_argument("--black_offset", type=int, default=100)
    ap.add_argument("--raw_max", type=int, default=2000)
    ap.add_argument("--p99", type=int, default=8000)
    ap.add_argument("--out_min", type=float, default=0.0)
    ap.add_argument("--out_max", type=float, default=65535.0)
    # performance
    ap.add_argument("--eval_mode", choices=["slice", "3d"], default="3d")
    ap.add_argument("--scene", type=int, default=None)
    ap.add_argument("--no-gpu", action="store_false", dest="gpu", default=True, help="Disable GPU for denoising")
    args = ap.parse_args()

    try:
        from bioio import BioImage
    except Exception:
        BioImage = None
    try:
        from cellpose import denoise as cp_denoise
    except Exception as e:
        print("Cellpose denoise not available in CP3 env:", e)
        sys.exit(1)

    def parse_channels(s: str, raw: str):
        if s.strip().lower() == "all":
            try:
                from bioio import BioImage  # optional
                da = BioImage(raw).data
                C = int(da.sizes["C"]) if hasattr(da, "sizes") and "C" in da.sizes else 1
                return list(range(C))
            except Exception:
                return [0]
        out = []
        for part in str(s).split(","):
            s2 = part.strip()
            if s2:
                try:
                    out.append(int(s2))
                except Exception:
                    pass
        return out or [0]

    tp_range = (args.tp_start, args.tp_end) if (args.tp_start and args.tp_end) else None
    channels = parse_channels(args.channels, args.raw)

    # Utilities
    def _ensure_zyx(a):
        if hasattr(a, "dims"):
            da = a
            if "Z" not in da.dims:
                da = da.expand_dims({"Z": 1})
            da = da.transpose("Z", "Y", "X")
            return np.asarray(da)
        arr = np.asarray(a)
        if arr.ndim == 2:
            return arr[None, ...]
        if arr.ndim == 3:
            return arr
        if arr.ndim >= 4 and all(d == 1 for d in arr.shape[:-3]):
            z, y, x = arr.shape[-3:]
            return arr.reshape(z, y, x)
        raise ValueError(f"Unsupported array shape {arr.shape}")

    def _log_mem(tag: str):
        if _PSUTIL:
            p = psutil.Process()
            rss = p.memory_info().rss / (1024**3)
            print(f"[MEM] {tag}: RSS={rss:.2f} GB", flush=True)

    def _iter_timepoints_tiff_dir(path: str, ch: int, tp_range: tuple[int,int] | None) -> Iterator[tuple[int, np.ndarray]]:
        """Yield per-timepoint volumes from a directory of TIFF files.

        Returns (1-based timepoint index, ZYX float32 numpy array) for each TIFF matching the channel.
        """
        dir_path = Path(path)
        if not dir_path.is_dir():
            raise ValueError(f"Path is not a directory: {path}")

        print(f"[CP3 Runner] Reading TIFFs from directory: {path}", flush=True)

        # Find all TIFF files matching the channel
        pattern = f"*_C{ch}_T*.tif"
        tiff_files = sorted(dir_path.glob(pattern))
        if not tiff_files:
            print(f"[CP3 Runner] No TIFF files found matching pattern: {pattern}", flush=True)
            return

        print(f"[CP3 Runner] Found {len(tiff_files)} TIFF files for channel {ch}", flush=True)

        # Parse timepoint from filename and filter by range
        for tiff_file in tiff_files:
            # Extract timepoint from filename (e.g., filename_C0_T0001.tif -> 1)
            match = re.search(r'_T(\d+)\.tif', tiff_file.name)
            if not match:
                print(f"[CP3 Runner] Skipping file (no timepoint): {tiff_file.name}", flush=True)
                continue

            t_idx = int(match.group(1))

            # Filter by timepoint range
            if tp_range is not None:
                if t_idx < tp_range[0] or t_idx > tp_range[1]:
                    continue

            # Load TIFF
            print(f"[CP3 Runner] Loading TIFF: {tiff_file.name}", flush=True)
            vol = imread(str(tiff_file))

            # Ensure ZYX shape
            if vol.ndim == 2:
                vol = vol[None, ...]
            elif vol.ndim != 3:
                print(f"[CP3 Runner] WARN: Unexpected shape {vol.shape}, attempting to reshape", flush=True)
                if vol.ndim >= 4:
                    # Try to squeeze out singleton dimensions
                    vol = np.squeeze(vol)
                    if vol.ndim != 3:
                        print(f"[CP3 Runner] ERROR: Cannot handle shape {vol.shape}", flush=True)
                        continue

            # Convert to float32
            vol = vol.astype(np.float32)

            yield (t_idx, vol)

    def _iter_timepoints_single_file(path: str, ch: int, tp_range: tuple[int,int] | None, scene_index: int | None):
        """Yield per-timepoint volumes using BioIO Dask to avoid loading full timelapse.

        Returns (1-based timepoint index, ZYX float32 numpy array) lazily per timepoint.
        """
        if BioImage is None:
            raise RuntimeError("bioio not installed in CP3 env; required for ND2/CZI/OME-TIFF")
        print(f"[CP3 Runner] Opening with BioImage: {path}", flush=True)
        bio = BioImage(path)
        # Optional scene selection (0-based)
        if scene_index is not None:
            try:
                bio.set_scene(scene_index)
                print(f"[CP3 Runner] set scene index={scene_index} current={getattr(bio, 'current_scene', None)}", flush=True)
            except Exception as e:
                print(f"[CP3 Runner] WARN: could not set scene {scene_index}: {e}", flush=True)
        try:
            print(f"[CP3 Runner] dims.order={getattr(bio.dims, 'order', 'unknown')} shape={getattr(bio, 'shape', 'unknown')}", flush=True)
        except Exception:
            pass
        # Print channel names and physical pixel sizes when available
        try:
            ch_names = getattr(bio, 'channel_names', None)
            if ch_names is not None:
                print(f"[CP3 Runner] channel_names={list(ch_names)}", flush=True)
        except Exception as e:
            print(f"[CP3 Runner] channel_names not available: {e}", flush=True)
        try:
            pps = getattr(bio, 'physical_pixel_sizes', None)
            if pps is not None:
                print(f"[CP3 Runner] voxel size (Z,Y,X)=({getattr(pps,'Z',None)},{getattr(pps,'Y',None)},{getattr(pps,'X',None)})", flush=True)
        except Exception:
            pass
        # Read metadata only to get counts; does not load pixel data
        try:
            da_meta = getattr(bio, 'xarray_dask_data', None)
            if da_meta is None:
                da_meta = bio.data  # fallback
            print(f"[CP3 Runner] xarray dims={getattr(da_meta, 'dims', 'unknown')} sizes={getattr(da_meta, 'sizes', {})}", flush=True)
            T = int(da_meta.sizes["T"]) if hasattr(da_meta, "sizes") and "T" in da_meta.sizes else 1
            C = int(da_meta.sizes["C"]) if hasattr(da_meta, "sizes") and "C" in da_meta.sizes else 1
            try:
                if hasattr(da_meta, 'coords') and 'C' in da_meta.coords:
                    ch_vals = list(da_meta.coords['C'].values)
                    print(f"[CP3 Runner] channel coords C={ch_vals}", flush=True)
            except Exception as e:
                print(f"[CP3 Runner] could not read channel coords: {e}", flush=True)
        except Exception:
            # Fallback if .data unavailable; assume at least one frame/channel
            T, C = 1, 1
        if ch < 0 or ch >= C:
            ch = 0
        # Determine zero-based iteration window from 1-based tp_range
        if tp_range is not None:
            s1, e1 = tp_range
            s0 = max(0, int(s1) - 1)
            e0 = min(T - 1, int(e1) - 1)
        else:
            s0, e0 = 0, T - 1
        for t in range(s0, e0 + 1):
            # Dask-delayed 4D array in CZYX order for this timepoint only
            print(f"[CP3 Runner] get_image_dask_data('CZYX', T={t})", flush=True)
            lazy_czyx = bio.get_image_dask_data("CZYX", T=t)
            try:
                print(f"[CP3 Runner] lazy_czyx: type={type(lazy_czyx)} shape={getattr(lazy_czyx, 'shape', None)} chunks={getattr(lazy_czyx, 'chunks', None)}", flush=True)
            except Exception:
                pass
            try:
                lazy_zyx = lazy_czyx[ch]  # select channel lazily
            except Exception:
                lazy_zyx = lazy_czyx[0]
            try:
                print(f"[CP3 Runner] lazy_zyx before compute: shape={getattr(lazy_zyx, 'shape', None)} chunks={getattr(lazy_zyx, 'chunks', None)}", flush=True)
            except Exception:
                pass
            _log_mem(f"before compute T={t+1} C={ch}")
            vol_np = lazy_zyx.compute()  # compute single TP+channel
            print(f"[CP3 Runner] computed: type={type(vol_np)} shape={getattr(vol_np, 'shape', None)} dtype={getattr(vol_np, 'dtype', None)} nbytes={getattr(vol_np, 'nbytes', None)}", flush=True)
            vol = np.asarray(vol_np, dtype=np.float32, order="C")
            del vol_np, lazy_zyx, lazy_czyx
            gc.collect()
            _log_mem(f"after compute T={t+1} C={ch}")
            yield (t + 1), vol

    def _apply_timepoint_range(tp_idx, tp_range):
        if tp_range is None:
            return True
        s, e = tp_range
        return (tp_idx >= s) and (tp_idx <= e)

    # ==== BFS_v1-style utility functions (volume-wise) ====
    def ConvertFloatToUint16(img: np.ndarray) -> np.ndarray:
        if img.dtype == np.uint16:
            return img
        minimum_val = float(img.min()) if img.size else 0.0
        maximum_val = float(img.max()) if img.size else 1.0
        scale = 1.0 if maximum_val == minimum_val else 65535.0 / (maximum_val - minimum_val)
        out = (img - minimum_val) * scale
        out[out < 0.0] = 0.0
        out[out > 65535.0] = 65535.0
        return out.astype(np.uint16)

    def RescaleInputImage(image_offset_corrected: np.ndarray, val1: float | None, val2: float | None, constant_mode: bool = False):
        if constant_mode:
            maximum_val = float(val1)
            scale = 65535.0 / maximum_val if maximum_val > 0 else 1.0
            image_rescaled = image_offset_corrected * scale
            image_rescaled = np.clip(image_rescaled, 0, 65535)
        else:
            minimum_val = float(image_offset_corrected.min()) if image_offset_corrected.size else 0.0
            maximum_val = float(image_offset_corrected.max()) if image_offset_corrected.size else 1.0
            scale = 1.0 if maximum_val == minimum_val else 65535.0 / (maximum_val - minimum_val)
            image_rescaled = (image_offset_corrected - minimum_val) * scale
        image_rescaled = np.clip(image_rescaled, 0, 65535)
        return image_rescaled.astype(np.uint16), scale

    # Denoiser
    print(f"[CP3 Runner] Initializing DenoiseModel with gpu={args.gpu}", flush=True)

    # Add explicit device check
    import torch
    if args.gpu and torch.cuda.is_available():
        print(f"[CP3 Runner] PyTorch CUDA available: {torch.cuda.device_count()} device(s)", flush=True)
        for i in range(torch.cuda.device_count()):
            print(f"[CP3 Runner]   GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
        print(f"[CP3 Runner] Current CUDA device: {torch.cuda.current_device()}", flush=True)

    model = cp_denoise.DenoiseModel(gpu=args.gpu, model_type="denoise_cyto", nchan=1, chan2=False)

    # Verify model device after initialization
    print("[CP3 Runner] Model initialized", flush=True)
    if hasattr(model, 'device'):
        print(f"[CP3 Runner] Model device: {model.device}", flush=True)
    if hasattr(model, 'net') and hasattr(model.net, 'device'):
        print(f"[CP3 Runner] Model.net device: {model.net.device}", flush=True)

    # Ensure output folders
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        print(f"[CP3 Runner] Input: {args.raw}", flush=True)
        print(f"[CP3 Runner] Mode: {args.mode}  Channels: {channels}  TP range: {tp_range}")

        # Detect if input is a directory of TIFFs or a single file
        input_path = Path(args.raw)
        is_tiff_dir = input_path.exists() and input_path.is_dir()

        if is_tiff_dir:
            print("[CP3 Runner] Input is a TIFF directory", flush=True)
        else:
            print("[CP3 Runner] Input is a single file (ND2/CZI/OME-TIFF)", flush=True)

        processed = 0
        for ch in channels:
            # Extract base stem ONCE per channel (before timepoint loop)
            # For TIFF directories, use directory name as stem
            # For single files, use file stem
            if is_tiff_dir:
                raw_stem = Path(args.raw).name  # directory name
            else:
                raw_stem = Path(args.raw).stem  # file stem

            # Determine scene index for filename suffix
            # Note: Scene subfolder creation is handled by parent (denoise.py)
            if args.scene is not None:
                scene_idx = args.scene
            elif '_S' in raw_stem and re.search(r'_S(\d+)$', raw_stem):
                # Extract scene from raw_stem (e.g., "filename_S0" -> scene_idx=0)
                scene_match = re.search(r'_S(\d+)$', raw_stem)
                scene_idx = int(scene_match.group(1))
            else:
                scene_idx = None

            print(f"[CP3 Runner] Channel {ch}: raw_stem={raw_stem}, scene_idx={scene_idx}", flush=True)

            # Choose appropriate iterator based on input type
            if is_tiff_dir:
                timepoint_iterator = _iter_timepoints_tiff_dir(args.raw, ch, tp_range)
            else:
                timepoint_iterator = _iter_timepoints_single_file(args.raw, ch, tp_range, args.scene)

            for t_idx, vol in timepoint_iterator:
                z, y, x = vol.shape
                print(f"[CP3 Runner] T={t_idx} C={ch} shape={vol.shape} min={vol.min():.1f} max={vol.max():.1f}", flush=True)
                _log_mem(f"after load T={t_idx} C={ch}")

                # Generate output filename (per timepoint)
                scene_suffix = f"_S{scene_idx}" if scene_idx is not None else ""
                base_filename = f"{raw_stem}{scene_suffix if args.scene is not None else ''}_C{ch}_T{t_idx:04d}"

                if args.save_raw:
                    raw_filename = f"{base_filename}_raw.tif"
                    # Output directly to out_root (parent already handles scene subfolder structure)
                    raw_out = out_root / raw_filename
                    imwrite(str(raw_out), vol.astype(np.uint16), compression='zlib')
                    print(f"[CP3 Runner] saved raw -> {raw_out}", flush=True)
                # Whole-volume rescale (BFS_v1 style)
                if args.mode == "dynamic":
                    vol_corr = vol
                    rescaled_u16, scale = RescaleInputImage(vol_corr, None, None, constant_mode=False)
                    print(f"[CP3 Runner] dynamic rescale scale={scale:.6f}", flush=True)
                else:
                    vol_corr = vol - float(args.black_offset)
                    vol_corr[vol_corr < 0] = 0
                    rescaled_u16, scale = RescaleInputImage(vol_corr, float(args.raw_max), float(args.p99), constant_mode=True)
                    print(f"[CP3 Runner] constant rescale scale={scale:.6f} (raw_max={args.raw_max}, p99={args.p99})", flush=True)
                _log_mem(f"after rescale T={t_idx} C={ch}")
                if args.eval_mode == "3d":
                    # One eval per 3D stack
                    local_p1 = float(np.percentile(rescaled_u16, 1))
                    local_p99 = float(np.percentile(rescaled_u16, 99))
                    local_norm = {"normalize": True, "norm3D": True, "lowhigh": [local_p1, local_p99]}
                    print(f"[CP3 Runner] eval 3D: lowhigh=[{local_p1:.1f},{local_p99:.1f}]", flush=True)
                    out = model.eval(x=rescaled_u16, channels=[0, 0], tile=False, normalize=local_norm)
                    # Ensure output shape is ZYX
                    if isinstance(out, np.ndarray) and out.ndim == 4 and out.shape[-1] == 1:
                        out = out[..., 0]
                    elif isinstance(out, np.ndarray) and out.ndim > 3:
                        out = np.squeeze(out)
                    if out.shape != rescaled_u16.shape:
                        print(f"[CP3 Runner] WARN: 3D output shape {out.shape} != input {rescaled_u16.shape}", flush=True)
                else:
                    # Per-slice (faster startup, lower memory)
                    out = np.zeros_like(rescaled_u16, dtype=np.float32)
                    for zi in range(z):
                        x2d = (rescaled_u16[zi] / 65535.0).astype(np.float32, copy=False)
                        sl = model.eval(x=x2d, channels=[0, 0], tile=False, normalize={"normalize": False})
                        if isinstance(sl, np.ndarray) and sl.ndim == 3 and sl.shape[-1] == 1:
                            sl = sl[..., 0]
                        elif isinstance(sl, np.ndarray) and sl.ndim > 2:
                            sl = np.squeeze(sl)
                        out[zi] = sl
                        if zi % max(1, z // 5) == 0:
                            _log_mem(f"denoise slice z={zi} T={t_idx} C={ch}")
                dn_out = ConvertFloatToUint16(out)

                # Generate denoised output filename
                denoised_filename = f"{base_filename}.tif"
                # Output directly to out_root (parent already handles scene subfolder structure)
                out_path = out_root / denoised_filename

                imwrite(str(out_path), dn_out, compression='zlib')
                print(f"[CP3 Runner] saved denoised -> {out_path}", flush=True)
                # free per-TP buffers to keep memory low
                del vol, vol_corr, rescaled_u16, out, dn_out
                gc.collect()
                _log_mem(f"after save T={t_idx} C={ch}")
                processed += 1
        print(f"[CP3 Runner] Processed {processed} timepoints into {out_root}", flush=True)
    except Exception as e:
        print("Denoise run failed:")
        print("Exception:", e)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()


