#!/usr/bin/env python3
"""Benchmark BFS tracking against HOCT on Cell Tracking Challenge (CTC) data.

Both trackers link the *same* detections, so the scores isolate linking
quality from segmentation quality. Results are scored with the CTC metrics
from ``py-ctcmetrics`` (LNK, BIO, OP_CLB, TRA, ...).

Expected CTC training-data layout (as downloaded from celltrackingchallenge.net)::

    <ctc_root>/<Dataset>/01/t000.tif ...           raw images (HOCT input)
    <ctc_root>/<Dataset>/01_GT/TRA/man_track*.tif   GT markers + man_track.txt
    <ctc_root>/<Dataset>/01_ST/SEG/man_seg*.tif     silver-truth segmentation

Steps (`run` reuses results made with the same configuration unless --overwrite)::

    python scripts/benchmark_ctc_tracking.py run   --ctc-root D:/CTC/training --out D:/ctc_bench \
        --datasets Fluo-N3DH-CE Fluo-C3DL-MDA231 --methods bfs hoct
    python scripts/benchmark_ctc_tracking.py score --ctc-root D:/CTC/training --out D:/ctc_bench
    python scripts/benchmark_ctc_tracking.py plot  --out D:/ctc_bench

To compare tracker versions scored in separate --out folders, add one series per run::

    python scripts/benchmark_ctc_tracking.py plot --out D:/ctc_figure \
        --run "BFS main" bfs D:/bench_main --run "BFS +763/764" bfs D:/bench_pr764 \
        --run HOCT hoct D:/bench_hoct

Detections (--detections):
    st   silver-truth full segmentations (default when present). Closest to the
         Cellpose masks BFS normally tracks.
    tra  GT tracking markers. Perfect detection, but in several datasets the
         markers are small spheres rather than full nuclei, which penalises
         BFS's overlap-based matching.
    errseg  the organizer's deliberately imperfect segmentation (<seq>_ERR_SEG),
         the input of the Cell Linking Benchmark. Shipped with the training data
         of the 16 CLB datasets only.
    <dir> any folder with one label mask per frame (e.g. BFS Cellpose output,
         sorted by the frame number in the file name) for end-to-end runs.

HOCT runs through its own CLI (``pip install "hoct[bioio]"``, ideally in a
separate environment); pass the executable with --hoct-cmd. HOCT's ILP uses
Gurobi; the pip-bundled Gurobi licence is size-limited, so full CTC sequences
may need a (free academic) licence.
"""

import argparse
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bfs2.tracking.ctc_export import write_ctc_results  # noqa: E402
from bfs2.tracking.frame_stream import read_frame  # noqa: E402
from bfs2.tracking.ooc_frames import VolumeSource  # noqa: E402
from bfs2.tracking.sparse_labels import SparseLabels  # noqa: E402

logger = logging.getLogger("benchmark_ctc")

# Voxel sizes (z, y, x) in microns from celltrackingchallenge.net/3d-datasets
# (checked 2026-09-25). Override with --scale.
DATASET_SCALES = {
    "Fluo-N3DH-CE": (1.0, 0.09, 0.09),
    "Fluo-N3DH-CHO": (1.0, 0.202, 0.202),
    "Fluo-C3DH-A549": (1.0, 0.126, 0.126),
    "Fluo-C3DH-A549-SIM": (1.0, 0.126, 0.126),
    "Fluo-C3DH-H157": (0.5, 0.126, 0.126),
    "Fluo-C3DL-MDA231": (6.0, 1.242, 1.242),
    "Fluo-N3DH-SIM+": (0.2, 0.125, 0.125),
    "Fluo-N3DL-DRO": (2.03, 0.406, 0.406),
    # 2D datasets: pixel sizes (y, x) in microns from celltrackingchallenge.net/2d-datasets
    # (checked 2026-09-25).
    "BF-C2DL-HSC": (0.645, 0.645),
    "BF-C2DL-MuSC": (0.645, 0.645),
    "DIC-C2DH-HeLa": (0.19, 0.19),
    "Fluo-C2DL-Huh7": (0.65, 0.65),
    "Fluo-C2DL-MSC": (0.3, 0.3),
    "Fluo-N2DH-GOWT1": (0.24, 0.24),
    "Fluo-N2DL-HeLa": (0.645, 0.645),
    "Fluo-N2DH-SIM+": (0.125, 0.125),
    "PhC-C2DH-U373": (0.65, 0.65),
    "PhC-C2DL-PSC": (1.6, 1.6),
}
# Sequences imaged differently from the rest of their dataset. The CTC page lists
# Fluo-C2DL-MSC as "0.3 x 0.3 (0.3977 x 0.3977)", objective "10x/0.3 (20x/0.75)", time
# step "20 (30)" without saying which sequence the values in parentheses belong to; they
# are taken to be the second's.
SEQUENCE_SCALES = {("Fluo-C2DL-MSC", "02"): (0.3977, 0.3977)}

# BFS runs through the app's own tracking entry point (bfs2.api.run_tracking) with the
# default processing_parameters.csv a new Streamlit/CLI project gets. --bfs-param KEY=VALUE
# overrides a CSV row, e.g. track_merge_split=true for the two-pass corrective run.
TWO_PASS_PARAMS = {"track_fragment_correction": "true", "track_fragment_rejoin": "true", "track_merge_split": "true"}

RUN_CONFIG = "run_config.json"  # written next to each result; results are reused only if it matches
METRICS = ["Valid", "TRA", "DET", "LNK", "CT", "TF", "BC", "CCA", "BIO", "OP_CLB"]
PLOT_METRICS = ["OP_CLB(0)", "LNK", "BIO(0)"]


def _frame_index(path: Path) -> int:
    digits = re.findall(r"\d+", path.stem)
    if not digits:
        raise ValueError(f"Cannot read a frame number from '{path.name}'. Mask files must end in a frame index.")
    return int(digits[-1])


def discover_sequences(ctc_root: Path, datasets: list[str] | None) -> list[tuple[str, str]]:
    names = datasets or sorted(p.name for p in ctc_root.iterdir() if p.is_dir())
    sequences = []
    for ds in names:
        for gt in sorted((ctc_root / ds).glob("[0-9][0-9]_GT")):
            if (gt / "TRA" / "man_track.txt").exists():
                sequences.append((ds, gt.name[:2]))
    if not sequences:
        raise FileNotFoundError(
            f"No CTC sequences with <seq>_GT/TRA/man_track.txt under {ctc_root} for datasets {names}. "
            f"Point --ctc-root at the extracted CTC *training* data."
        )
    return sequences


def prepare_detections(ctc_root: Path, ds: str, seq: str, source: str, out: Path) -> tuple[Path, Path, str]:
    """Link GT-annotated frames into ``<out>/{detections,images}/<ds>/<seq>/tNNN.tif`` so both trackers read identical files."""
    st_dir = ctc_root / ds / f"{seq}_ST" / "SEG"
    if source == "st" and not any(st_dir.glob("*.tif")):
        logger.warning(f"{ds}/{seq}: no silver truth at {st_dir}; falling back to GT TRA markers")
        source = "tra"
    src_dir = {
        "st": st_dir,
        "tra": ctc_root / ds / f"{seq}_GT" / "TRA",
        "errseg": ctc_root / ds / f"{seq}_ERR_SEG",
    }.get(source, Path(source))

    # Track exactly the GT-annotated frames (e.g. Fluo-N3DH-CE annotates 195 of 250). Results are
    # numbered from 0 and py-ctcmetrics pairs them with GT masks in frame order, so GT must be 0..N-1.
    gt_frames = sorted(_frame_index(p) for p in (ctc_root / ds / f"{seq}_GT" / "TRA").glob("*.tif"))
    if gt_frames != list(range(len(gt_frames))):
        raise ValueError(
            f"{ds}/{seq}: GT TRA masks must cover frames 0..N-1 without gaps, found {len(gt_frames)} "
            f"masks spanning frames {gt_frames[0]}..{gt_frames[-1]}. This dataset layout is not supported."
        )
    detections = {_frame_index(p): p for p in src_dir.glob("*.tif")}
    images = {_frame_index(p): p for p in (ctc_root / ds / seq).glob("*.tif")}
    missing = [t for t in gt_frames if t not in detections or t not in images]
    if missing:
        raise ValueError(
            f"{ds}/{seq}: no detection mask in {src_dir} or no image for GT frames {missing[:10]}"
            f"{' ...' if len(missing) > 10 else ''}. Detections and images need one file per GT frame."
        )

    det_dir = out / "detections" / ds / seq
    img_dir = out / "images" / ds / seq
    digits = max(3, len(str(len(gt_frames) - 1)))
    for dst_dir, srcs in ((det_dir, detections), (img_dir, images)):
        dst_dir.mkdir(parents=True, exist_ok=True)
        for t in gt_frames:
            # Always relink so a changed --detections source never reuses stale masks.
            dst = dst_dir / f"t{t:0{digits}d}.tif"
            dst.unlink(missing_ok=True)
            try:
                os.link(srcs[t], dst)
            except OSError:
                shutil.copy2(srcs[t], dst)
    return det_dir, img_dir, source if source in ("st", "tra", "errseg") else str(src_dir.resolve())


def app_default_params() -> dict[str, str]:
    """The processing_parameters.csv a new BFS project starts with, read back as the app reads it."""
    from bfs2.config.params_io import ensure_default_params

    with tempfile.TemporaryDirectory() as tmp:
        return ensure_default_params(Path(tmp) / "processing_parameters.csv")


def run_bfs(
    det_dir: Path, image_dir: Path, res_dir: Path, scale: tuple[float, ...] | None, overrides: dict[str, str]
) -> float:
    """Track with ``bfs2.api.run_tracking`` exactly as the app does, then export to CTC.

    The raw images go in the way a project's preprocessed images do: named like the masks
    they were segmented from, in the folder ``track_intensity_image_folder`` points at, so
    the tracker's appearance term sees what HOCT sees. ``--bfs-param
    track_appearance_weight=0`` tracks on the masks alone.

    Every step the app runs (corrective passes, outlier splitting, mitosis cleanup, track
    filters, id compaction) is included because the export reads the app's own outputs:
    ``*_tracked.tif`` (voxels labelled by track id) and ``tracking_data.json`` (lineage).
    """
    from bfs2.adapters.params_adapter import params_to_tracking_request
    from bfs2.api import run_tracking

    files = sorted(det_dir.glob("*.tif"))
    params = app_default_params()
    if scale:
        # A single-plane recording has no axial sampling. Giving it the lateral pixel size
        # (anisotropy 1) is the neutral choice: every centroid sits on z = 0, so z never
        # enters a distance, and a mask's "volume" is its area times one pixel, which keeps
        # every volume ratio the tracker tests equal to the area ratio.
        params["voxel_z_um"] = str(scale[0] if len(scale) == 3 else scale[-1])
        params["voxel_xy_um"] = str(scale[-1])
    params.update(overrides)

    work = res_dir.parent / f"{res_dir.name}_bfs_app"
    shutil.rmtree(work, ignore_errors=True)
    masks_dir, images_dir, tracks_dir = work / "masks", work / "images", work / "tracked"
    masks_dir.mkdir(parents=True)
    images_dir.mkdir()
    for t, f in enumerate(files):  # the app discovers masks by name: <position>_C<c>_T<t>_cp_masks.tif
        stem = f"ctc_S0_C0_T{t:04d}"
        for src, dst in ((f, masks_dir / f"{stem}_cp_masks.tif"), (image_dir / f.name, images_dir / f"{stem}.tif")):
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
    if not params.get("track_intensity_image_folder"):
        params["track_intensity_image_folder"] = str(images_dir)

    request = params_to_tracking_request(params, masks_dir=masks_dir, output_dir=tracks_dir)
    # Time the app's tracking plus the CTC export, matching HOCT's end-to-end CLI timing.
    start = time.perf_counter()
    result = run_tracking(request)
    if not result.success:
        raise RuntimeError(f"BFS tracking failed on {det_dir}: {result.error_message}")

    group_dirs = [p.parent for p in tracks_dir.rglob("tracking_data.json")]
    if len(group_dirs) != 1:
        raise RuntimeError(f"Expected one tracked position under {tracks_dir}, found {group_dirs}")
    group = group_dirs[0]
    track_json = json.loads((group / "tracking_data.json").read_text(encoding="utf-8"))["tracks"]
    # A tracked mask labels each voxel with its track id, and a track has at most one
    # nucleus per frame, so (t, track id) names a nucleus even after the corrective pass
    # has re-cut the segmentation.
    tracks = {
        int(tid): [
            SimpleNamespace(timepoint=int(e["timepoint"]), label_id=int(tid), parent_id=e["parent_id"]) for e in entries
        ]
        for tid, entries in track_json.items()
    }
    tracked = {_frame_index(p.with_name(p.name.replace("_tracked", ""))): p for p in group.glob("*_tracked.tif")}

    out_of_core = str(params.get("track_ooc", "")).strip().lower() in ("true", "1", "yes")

    def load_mask(t: int) -> SparseLabels | VolumeSource:
        if t in tracked and out_of_core:  # the tracked mask's file, relabelled a slab at a time
            return VolumeSource(tracked[t])
        if t in tracked:  # the tracked mask's foreground, read a block of planes at a time
            return read_frame(tracked[t], keep_dtype=True).sparse
        with tifffile.TiffFile(files[t]) as tf:  # no tracked mask: an empty frame of the input's shape
            series = tf.series[0]
            return SparseLabels(tuple(series.shape), np.zeros(0, np.int64), np.zeros(0, series.dtype))

    write_ctc_results(tracks, load_mask, len(files), res_dir)
    seconds = time.perf_counter() - start
    (res_dir / "bfs_params.json").write_text(json.dumps(params, indent=2, sort_keys=True), encoding="utf-8")
    return seconds


def run_hoct(image_dir: Path, det_dir: Path, res_dir: Path, scale: tuple[float, ...] | None, args) -> float:
    cmd = [
        *shlex.split(args.hoct_cmd),
        "track",
        str(image_dir),
        str(det_dir),
        "-o",
        str(res_dir),
        "-f",
        "ctc",
        "--overwrite",
        "-d",
        args.hoct_device,
    ]
    if scale:
        for v in (1.0, *scale):  # HOCT expects 't z y x'
            cmd += ["--scale", str(v)]
    cmd += shlex.split(args.hoct_args)
    logger.info("Running: " + " ".join(cmd))
    start = time.perf_counter()
    subprocess.run(cmd, check=True)
    return time.perf_counter() - start


def _results_match(res_dir: Path, config: dict, n_frames: int) -> bool:
    """True when ``res_dir`` holds a complete result produced with exactly ``config``."""
    config_path = res_dir / RUN_CONFIG
    if not (config_path.exists() and (res_dir / "res_track.txt").exists()):
        return False
    if len(list(res_dir.glob("mask*.tif"))) != n_frames:
        return False
    return json.loads(config_path.read_text(encoding="utf-8")) == json.loads(json.dumps(config))


def monitor_gpu_selector(visible: str | None) -> str | None:
    """The ``nvidia-smi -i`` selector for the GPU a tracker sees as CUDA device 0.

    That is the FIRST entry of ``CUDA_VISIBLE_DEVICES`` (an index or a GPU UUID, both of
    which ``nvidia-smi -i`` accepts), or physical GPU 0 when the variable is unset. An
    explicitly empty value hides every GPU from the tracker, so there is none to monitor.
    """
    if visible is None:
        return "0"
    first = visible.split(",")[0].strip()
    return first or None


class ResourceMonitor:
    """Peak host RAM, CPU time and GPU memory of one tracker run.

    RAM is the resident set of this process plus every descendant (HOCT runs as a
    subprocess, BFS in-process), sampled every 0.1 s; run each tracker in a fresh
    process (--sequences) so both totals include the interpreter and imports. GPU memory
    is the whole device's used memory, because WSL2 does not report it per process: run
    with CUDA_VISIBLE_DEVICES set to one otherwise idle GPU and nothing else on it.
    """

    def __init__(self, interval: float = 0.1):
        import threading

        import psutil

        self._psutil, self._proc, self._interval = psutil, psutil.Process(), interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample_ram, daemon=True)
        self.peak_rss = self.base_rss = self._tree_rss()
        self.gpu_samples: list[float] = []
        self._gpu_index = monitor_gpu_selector(os.environ.get("CUDA_VISIBLE_DEVICES"))
        self._smi = None

    def _tree_rss(self) -> int:
        total = 0
        for p in [self._proc, *self._proc.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except self._psutil.Error:
                pass
        return total

    def _sample_ram(self) -> None:
        while not self._stop.wait(self._interval):
            self.peak_rss = max(self.peak_rss, self._tree_rss())

    def _read_gpu(self) -> None:
        for line in self._smi.stdout:
            try:
                self.gpu_samples.append(float(line.strip()))
            except ValueError:
                pass

    def __enter__(self):
        import threading

        smi = shutil.which("nvidia-smi")
        if smi and self._gpu_index is not None:
            self._smi = subprocess.Popen(
                [smi, "-i", self._gpu_index, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "100"],
                stdout=subprocess.PIPE,
                text=True,
            )
            threading.Thread(target=self._read_gpu, daemon=True).start()
            time.sleep(0.5)  # idle baseline before the tracker allocates anything
        self._gpu_base = min(self.gpu_samples) if self.gpu_samples else float("nan")
        c = self._proc.cpu_times()
        self._cpu0 = c.user + c.system + c.children_user + c.children_system
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        if self._smi:
            time.sleep(0.3)
            self._smi.terminate()
            try:
                self._smi.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._smi.kill()
                self._smi.wait()
            self._smi.stdout.close()
        c = self._proc.cpu_times()
        self.cpu_seconds = c.user + c.system + c.children_user + c.children_system - self._cpu0
        return False

    def summary(self) -> dict:
        peak_gpu = max(self.gpu_samples) if self.gpu_samples else float("nan")
        return {
            "cpu_seconds": round(self.cpu_seconds, 1),
            "peak_ram_gb": round(self.peak_rss / 2**30, 2),
            "ram_before_gb": round(self.base_rss / 2**30, 2),
            "peak_gpu_gb": round(peak_gpu / 1024, 2),
            "gpu_idle_gb": round(self._gpu_base / 1024, 2),
        }


def _is_planar(path: Path) -> bool:
    """``tifffile.imread(path).ndim == 2``, decoding at most one plane: a series of several pages reads as 3-D or more."""
    with tifffile.TiffFile(path) as tf:
        if len(tf.series[0].pages) > 1:
            return False
    return tifffile.imread(path).ndim == 2


def cmd_run(args) -> None:
    ctc_root, out = Path(args.ctc_root), Path(args.out)
    params = dict(p.split("=", 1) for p in args.bfs_param)
    if args.two_pass:
        params = {**TWO_PASS_PARAMS, **params}
    timings_path = out / "timings.csv"

    for ds, seq in discover_sequences(ctc_root, args.datasets):
        if args.sequences and seq not in args.sequences:
            continue
        det_dir, img_dir, det_source = prepare_detections(ctc_root, ds, seq, args.detections, out)
        scale = tuple(args.scale) if args.scale else SEQUENCE_SCALES.get((ds, seq), DATASET_SCALES.get(ds))
        if scale is None:
            logger.warning(f"{ds}: no voxel scale known; treating voxels as isotropic (pass --scale)")
        elif _is_planar(next(det_dir.glob("*.tif"))):
            scale = scale[-2:]

        n_frames = len(list(det_dir.glob("*.tif")))
        for method in args.methods:
            res_dir = out / method / ds / f"{seq}_RES"
            config = {"detections": det_source, "scale": list(scale) if scale else None}
            if method == "bfs":
                config["bfs_params"] = params
                config["bfs_images"] = True
            else:
                config.update(hoct_cmd=args.hoct_cmd, hoct_args=args.hoct_args, hoct_device=args.hoct_device)
            if not args.overwrite and _results_match(res_dir, config, n_frames):
                logger.info(f"{method} {ds}/{seq}: complete results with the same configuration exist, skipping")
                continue
            logger.info(f"{method} {ds}/{seq}: tracking {det_source} detections")
            with ResourceMonitor() as monitor:
                if method == "bfs":
                    seconds = run_bfs(det_dir, img_dir, res_dir, scale, params)
                else:
                    seconds = run_hoct(img_dir, det_dir, res_dir, scale, args)
            (res_dir / RUN_CONFIG).write_text(json.dumps(config, indent=2), encoding="utf-8")
            row = {
                "method": method,
                "dataset": ds,
                "sequence": seq,
                "detections": det_source,
                "seconds": round(seconds, 2),
                **monitor.summary(),
            }
            record_timing(timings_path, row)


def record_timing(timings_path: Path, row: dict) -> None:
    """Add ``row`` to ``timings.csv``, replacing an earlier row for the same method and sequence.

    The file is read back right before writing, not once at startup: several runs
    (one per sequence) share one ``--out``, and a table read at startup and written
    after a run of many minutes drops every row a concurrent run wrote meanwhile.
    """
    timings_path.parent.mkdir(parents=True, exist_ok=True)
    timings = pd.read_csv(timings_path, dtype={"sequence": str}).to_dict("records") if timings_path.exists() else []
    key = (row["method"], row["dataset"], row["sequence"])
    timings = [r for r in timings if (r["method"], r["dataset"], r["sequence"]) != key] + [row]
    tmp = timings_path.with_name(f"{timings_path.name}.{os.getpid()}.tmp")
    pd.DataFrame(timings).to_csv(tmp, index=False)
    os.replace(tmp, timings_path)  # a concurrent reader never sees a half-written table


def cmd_score(args) -> None:
    from ctc_metrics import evaluate_sequence

    ctc_root, out = Path(args.ctc_root), Path(args.out)
    rows = []
    for ds, seq in discover_sequences(ctc_root, args.datasets):
        for method in args.methods:
            res_dir = out / method / ds / f"{seq}_RES"
            if not (res_dir / "res_track.txt").exists():
                logger.warning(f"{method} {ds}/{seq}: no results at {res_dir}, skipping")
                continue
            scores = evaluate_sequence(
                str(res_dir), str(ctc_root / ds / f"{seq}_GT"), metrics=list(METRICS), threads=args.threads
            )
            rows.append({"method": method, "dataset": ds, "sequence": seq, **scores})

    if not rows:
        raise FileNotFoundError(f"No results found under {out}. Run the 'run' step first.")
    scores_df = pd.DataFrame(rows)
    scores_df.to_csv(out / "scores.csv", index=False)
    summary = scores_df.groupby(["dataset", "method"])[[m for m in PLOT_METRICS if m in scores_df]].mean()
    print(summary.round(3).to_string())
    print(f"\nScores written to {out / 'scores.csv'}")


def cmd_plot(args) -> None:
    import matplotlib.pyplot as plt

    out = Path(args.out)
    # Each run is (label, method, folder holding scores.csv); default: every method in <out>/scores.csv.
    runs = args.run or [
        ({"bfs": "BFS", "hoct": "HOCT"}.get(m, m), m, str(out))
        for m in sorted(pd.read_csv(out / "scores.csv")["method"].unique())
    ]
    frames = []
    for label, method, run_dir in runs:
        run_scores = pd.read_csv(Path(run_dir) / "scores.csv", dtype={"sequence": str})
        run_scores = run_scores[run_scores["method"] == method]
        if run_scores.empty:
            raise ValueError(f"No '{method}' scores in {Path(run_dir) / 'scores.csv'} for run '{label}'.")
        frames.append(run_scores.assign(run=label))
    scores_df = pd.concat(frames, ignore_index=True)
    labels = [label for label, _, _ in runs]
    means = scores_df.groupby(["dataset", "run"])[PLOT_METRICS].mean()
    out.mkdir(parents=True, exist_ok=True)
    means.round(4).to_csv(out / "ctc_comparison.csv")
    datasets = sorted(scores_df["dataset"].unique())
    palette = ["#2a78d6", "#6fb1f0", "#8a8a8a", "#e8850c", "#1b9e77", "#b04a9c"]

    fig, axes = plt.subplots(
        1,
        len(PLOT_METRICS),
        figsize=(4.2 * len(PLOT_METRICS), (0.25 * len(labels) + 0.3) * len(datasets) + 1.8),
        sharey=True,
    )
    y = np.arange(len(datasets))
    height = 0.8 / len(labels)
    for ax, metric in zip(axes, PLOT_METRICS, strict=True):
        for i, label in enumerate(labels):
            vals = [means[metric].get((ds, label), np.nan) for ds in datasets]
            ax.barh(
                y + (i - (len(labels) - 1) / 2) * height,
                vals,
                height * 0.9,
                color=palette[i % len(palette)],
                label=label,
            )
        ax.set_title(metric.replace("(0)", "").replace("OP_", ""))
        ax.set_xlim(0, 1)
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, datasets)
    axes[0].invert_yaxis()
    handles, _ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 0))
    fig.suptitle("CTC linking benchmark (same detections, mean over sequences)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(out / f"ctc_comparison.{ext}", dpi=200)
    print(f"Figure written to {out / 'ctc_comparison.png'} (+ .svg)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, needs_root=True):
        if needs_root:
            p.add_argument("--ctc-root", required=True, help="Folder containing CTC training datasets")
            p.add_argument("--datasets", nargs="*", help="Dataset names (default: all found)")
            p.add_argument("--methods", nargs="+", default=["bfs", "hoct"], choices=["bfs", "hoct"])
        p.add_argument("--out", required=True, help="Benchmark output folder")

    p_run = sub.add_parser("run", help="Track sequences with BFS and/or HOCT")
    common(p_run)
    p_run.add_argument(
        "--detections", default="st", help="'st', 'tra', 'errseg' (<seq>_ERR_SEG), or a folder of per-frame masks"
    )
    p_run.add_argument(
        "--scale",
        nargs="+",
        type=float,
        metavar="UM",
        help="Voxel size override, 'Z Y X' for 3D or 'Y X' for 2D (applies to every dataset in this call)",
    )
    p_run.add_argument(
        "--bfs-param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a row of the app's default processing_parameters.csv, e.g. track_global_window=3",
    )
    p_run.add_argument(
        "--two-pass",
        action="store_true",
        help="Enable the corrective second pass (" + ", ".join(TWO_PASS_PARAMS) + ")",
    )
    p_run.add_argument("--hoct-cmd", default="hoct", help="HOCT executable, e.g. 'C:/envs/hoct/Scripts/hoct.exe'")
    p_run.add_argument("--hoct-device", default="cuda", choices=["cuda", "cpu", "mps"])
    p_run.add_argument("--hoct-args", default="", help="Extra HOCT CLI args, e.g. '-m ctc_v0'")
    p_run.add_argument("--sequences", nargs="*", help="Sequence ids to run, e.g. 01 (default: all)")
    p_run.add_argument("--overwrite", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_score = sub.add_parser("score", help="Score results against CTC ground truth -> scores.csv")
    common(p_score)
    p_score.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Scoring worker processes; each holds full 3D masks in RAM (0 = all CPUs)",
    )
    p_score.set_defaults(func=cmd_score)

    p_plot = sub.add_parser("plot", help="Plot scores -> ctc_comparison.png/.svg/.csv")
    common(p_plot, needs_root=False)
    p_plot.add_argument(
        "--run",
        nargs=3,
        action="append",
        metavar=("LABEL", "METHOD", "DIR"),
        help="Add one bar series: METHOD's scores from DIR/scores.csv, shown as LABEL. Repeat per series, "
        "e.g. --run 'BFS main' bfs C:/bench_main --run HOCT hoct C:/bench_hoct (default: every method in --out)",
    )
    p_plot.set_defaults(func=cmd_plot)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
