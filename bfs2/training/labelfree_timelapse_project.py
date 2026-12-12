"""Build a label-free TRAINING project from a processed time-lapse position (``bfs make_labelfree_project``).

``bfs train_labelfree`` trains on a BFS project: brightfield inputs, fluorescence targets, and optionally gold masks
and a table of mitotic objects. For a time-lapse position that has already been preprocessed (and tracked), this
writes such a project for chosen frames, with three things a plain copy would not have:

- **The model's z spacing.** A label-free model learns the brightfield defocus pattern per z plane, so it must be
  trained on the grid it predicts on. With ``model_voxel_z_um`` set, inputs and targets are resampled along z with the
  same linear resampling prediction uses (``lf_model_voxel_z_um``); masks with nearest neighbour.
- **Gold masks and division objects from the tracks.** With ``tracks_dir`` (a tracked position of the fluorescence
  channel), the tracked masks become the gold masks (labels are track ids, so one nucleus keeps its label across
  frames) and every division in the lineage becomes rows of a predictions table: the mother in her last four frames as
  ``metaphase``, each daughter in her first three as ``telophase``. That table is what the trainer's mitotic
  oversampling and mitotic-centred crops read, so no phase classifier is needed.
- **A dimmed copy.** With ``dim_to_mean`` and the camera's measured values, the brightfield of each frame is dimmed on
  the recorded grid to that mid-plane mean before resampling (``labelfree_noise_aug``). Copies of the held-out frames
  at the light levels a model will meet are what ``bfs train_labelfree --holdout-copy-dirs`` selects a checkpoint on.

Kept free of torch: it runs wherever the project's TIFFs can be read.
"""

from __future__ import annotations

import csv
import json
import shutil
import threading
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import tifffile
from scipy import ndimage as ndi

from bfs2.config.params_io import load_params_csv
from bfs2.config.voxel_sampling import (
    _PARAM_ANISOTROPY_KEYS,
    _PARAM_VOXEL_XY_KEYS,
    _PARAM_VOXEL_Z_KEYS,
    _first_positive,
)
from bfs2.preprocessing.label_free_temporal import clamped_frame_indices, split_timepoint
from bfs2.preprocessing.label_free_z_resample import resolve_lf_z_resample_factor, to_model_z_grid
from bfs2.training.labelfree_noise_aug import Camera, dim_factor_for_mean, dim_volume
from bfs2.training.labelfree_project import discover_project_pairs, find_param_csv
from bfs2.utils.logging_setup import get_logger
from bfs2.utils.path_utils import atomic_replace, win_safe_path

logger = get_logger(__name__)

#: Frames of a division that are written as mitotic objects: the mother's last N and each daughter's first M.
MOTHER_FRAMES = 4
DAUGHTER_FRAMES = 3
DIVISIONS_FOLDER = "track_divisions"
RECORD_NAME = "labelfree_project.json"


@dataclass
class LabelFreeProjectResult:
    """What ``make_labelfree_project`` wrote."""

    output_dir: Path
    scene: str
    timepoints: list[int]
    z_factor: float | None  # None: written on the source project's own z grid
    n_inputs: int
    n_targets: int
    n_masks: int
    n_division_objects: int
    dim_factors: dict[int, float]  # timepoint -> factor; empty when not dimmed


def parse_timepoints(text: str) -> list[int]:
    """``"1-100"`` or ``"5,13-15,23"`` as a sorted list of timepoints; blank is ``[]``.

    Raises:
        ValueError: If a part is not a number or a ``first-last`` range.
    """
    out: set[int] = set()
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        first, dash, last = part.partition("-")
        try:
            lo = int(first)
            hi = int(last) if dash else lo
        except ValueError:
            raise ValueError(f"timepoints {text!r}: {part!r} is not a timepoint or a first-last range.") from None
        if hi < lo:
            raise ValueError(f"timepoints {text!r}: range {part!r} runs backwards.")
        out.update(range(lo, hi + 1))
    return sorted(out)


def _timepoint(path: Path) -> int:
    parts = split_timepoint(path.name)
    if parts is None:
        raise ValueError(f"{path.name} has no _T<timepoint> in its name.")
    return parts[1]


def _write_stack(path: Path, volume: np.ndarray) -> None:
    """Write as the preprocessing stages write a stack (BigTIFF, zstd, axes ZYX), through a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")  # not *.tif: project discovery must never pick up a half-written file
    tifffile.imwrite(
        win_safe_path(tmp),
        volume,
        compression="zstd",
        compressionargs={"level": 3},
        bigtiff=True,
        photometric="minisblack",  # a stack of 4 or fewer planes would otherwise be written as one RGB page
        metadata={"axes": "ZYX"},
    )
    atomic_replace(tmp, path)


def _copy_alignment_provenance(source_folder: Path, output_folder: Path, scene: str) -> None:
    """Carry the target folder's bead-alignment markers over, so ``--use-aligned`` reads the output as the source."""
    from bfs2.preprocessing.channel_alignment import ALIGNED_MANIFEST, ALIGNED_SENTINEL

    for marker in (Path(ALIGNED_MANIFEST), Path(scene) / ALIGNED_SENTINEL):
        if (source_folder / marker).is_file():
            (output_folder / marker).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_folder / marker, output_folder / marker)


def resample_intensity(volume: np.ndarray, factor: float | None) -> np.ndarray:
    """``volume`` on the model's z grid in its own dtype (linear along z, rounded and clipped for integers)."""
    if factor is None:
        return volume
    resampled = to_model_z_grid(volume, factor)
    if np.issubdtype(volume.dtype, np.integer):
        info = np.iinfo(volume.dtype)
        return np.clip(np.rint(resampled), info.min, info.max).astype(volume.dtype)
    return resampled.astype(volume.dtype)


def resample_labels(labels: np.ndarray, factor: float | None) -> np.ndarray:
    """A label volume on the model's z grid (nearest neighbour along z, so no label is invented)."""
    if factor is None:
        return labels
    n_z = max(1, round(labels.shape[0] * factor))
    return ndi.zoom(labels, (n_z / labels.shape[0], 1, 1), order=0, mode="nearest", grid_mode=True).astype(labels.dtype)


def division_objects(tracks_json: dict[str, list[dict[str, Any]]]) -> list[tuple[int, int, str]]:
    """``(track_id, timepoint, class)`` for every nucleus in a division, sorted by timepoint and track id.

    ``tracks_json`` is ``tracking_data.json``'s ``tracks``. Tracks are cut into segments at divisions and at frame
    gaps, as the tracking export does; a division is a segment with two or more successors. A track that only
    continues after a gap has a single successor and is not a division, unless a child of it was born inside the
    gap. The mother is ``metaphase`` in her last ``MOTHER_FRAMES`` frames and each daughter ``telophase`` in her
    first ``DAUGHTER_FRAMES`` (fewer when the segment is shorter).
    """
    from bfs2.tracking.ctc_export import build_ctc_lineage

    tracks = {
        int(track_id): [
            SimpleNamespace(timepoint=int(e["timepoint"]), label_id=int(track_id), parent_id=e["parent_id"])
            for e in entries
        ]
        for track_id, entries in tracks_json.items()
    }
    node_to_segment, segments = build_ctc_lineage(tracks)
    track_of = {(t, segment): track_id for (t, track_id), segment in node_to_segment.items()}
    span = {segment: (begin, end) for segment, begin, end, _parent in segments}
    children: dict[int, list[int]] = defaultdict(list)
    for segment, _begin, _end, parent in segments:
        if parent:
            children[parent].append(segment)

    found: dict[tuple[int, int], str] = {}
    for mother, daughters in children.items():
        if len(daughters) < 2:
            continue
        begin, end = span[mother]
        for t in range(max(begin, end - MOTHER_FRAMES + 1), end + 1):
            found.setdefault((t, track_of[(t, mother)]), "metaphase")
        for daughter in daughters:
            begin, end = span[daughter]
            for t in range(begin, min(end, begin + DAUGHTER_FRAMES - 1) + 1):
                found.setdefault((t, track_of[(t, daughter)]), "telophase")
    return [(track_id, t, phase) for (t, track_id), phase in sorted(found.items())]


def _write_params(source_csv: Path, output_dir: Path, model_voxel_z_um: float | None) -> None:
    """The source project's settings; after z resampling, with the z spacing and the anisotropy the stacks now have.

    ``anisotropy_ratio`` is derived from the voxel size, so it is recomputed, and cleared when the XY size is unknown.
    """
    with source_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if model_voxel_z_um is not None:
        voxel_xy = _first_positive({r[0]: r[1] for r in rows if len(r) > 1}, _PARAM_VOXEL_XY_KEYS)
        replacement = dict.fromkeys(_PARAM_VOXEL_Z_KEYS, f"{model_voxel_z_um:g}")
        replacement.update(
            dict.fromkeys(_PARAM_ANISOTROPY_KEYS, "" if voxel_xy is None else str(model_voxel_z_um / voxel_xy))
        )
        rows = [[r[0], replacement[r[0]], *r[2:]] if len(r) > 1 and r[0] in replacement else r for r in rows]
    target = output_dir / "configs" / "processing_parameters.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)


def make_labelfree_project(
    source_project: str | Path,
    output_project: str | Path,
    *,
    scene: str = "",
    timepoints: Sequence[int] = (),
    compartment: str = "nuclei",
    fl_source: str = "preprocessed",
    use_aligned: str = "auto",
    model_voxel_z_um: float | None = None,
    temporal_context: int = 0,
    tracks_dir: str | Path | None = None,
    dim_to_mean: float | None = None,
    camera: Camera | None = None,
    dim_seed: Sequence[int] = (0,),
    workers: int = 4,
) -> LabelFreeProjectResult:
    """Write a label-free training project for one position of ``source_project`` (see the module docstring).

    Args:
        source_project: A preprocessed BFS project: brightfield in its raw folder, fluorescence in ``fl_source``.
        output_project: The project to write; must not hold files yet.
        scene: The position's folder name. Blank takes the project's only position.
        timepoints: Frames to write with a target. Empty takes every frame that has both channels.
        compartment: ``nuclei`` or ``cell``: which fluorescence channel is the target.
        fl_source: The target's preprocessed folder, as ``bfs train_labelfree --fl-source`` names it.
        use_aligned: As ``bfs train_labelfree --use-aligned``.
        model_voxel_z_um: The model's z spacing. ``None`` writes the source project's own grid.
        temporal_context: Also write the brightfield of this many frames on each side of every timepoint.
        tracks_dir: The position's tracked folder (``tracking_data.json`` and ``*_tracked.tif``) for gold masks and
            division objects. ``None`` writes neither.
        dim_to_mean: Dim each brightfield frame to this mid-plane mean (camera counts). ``None`` leaves it as recorded.
        camera: The recording camera's measured values; needed with ``dim_to_mean``.
        dim_seed: Seed of the dimming; the frame's timepoint is appended, so every frame has its own stream.
        workers: Files written at once. Dimming holds about 40 bytes per voxel of a stack while it runs.

    Raises:
        ValueError: If the position, the timepoints, the z spacing or the tracks cannot be used as asked.
        FileExistsError: If ``output_project`` already holds files.

    A build that fails part-way removes what it wrote: ``output_project`` held nothing before.
    """
    source, output = Path(source_project), Path(output_project)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} already holds files; write the training project to a new folder.")
    if temporal_context < 0:
        raise ValueError(f"temporal_context must be 0 or more, got {temporal_context}.")
    if dim_to_mean is not None and camera is None:
        raise ValueError(
            "dim_to_mean needs the camera: its measured offset (counts), gain (counts per electron) and read noise "
            "(counts), as offset,gain,read_noise."
        )

    params_csv = find_param_csv(source)
    params = load_params_csv(params_csv)
    z_factor = (
        None
        if model_voxel_z_um is None
        else resolve_lf_z_resample_factor({**params, "lf_model_voxel_z_um": model_voxel_z_um})
    )

    pairs = discover_project_pairs(source, compartment, fl_source, use_aligned)
    scenes = sorted({p.input_path.parent.name for p in pairs})
    if not scene:
        if len(scenes) != 1:
            raise ValueError(f"{source} holds {len(scenes)} positions with both channels ({scenes}); name one.")
        scene = scenes[0]
    by_tp = {_timepoint(p.input_path): p for p in pairs if p.input_path.parent.name == scene}
    if not by_tp:
        raise ValueError(f"Position {scene!r} has no frame with both channels in {source}. Positions: {scenes}.")
    wanted = sorted(timepoints) if timepoints else sorted(by_tp)
    missing = [t for t in wanted if t not in by_tp]
    if missing:
        raise ValueError(f"Position {scene!r} has no brightfield and target pair at timepoint(s) {missing}.")

    # Brightfield frames: the targets' own, plus the temporal context clamped to the frames the position has.
    input_dir = by_tp[wanted[0]].input_path.parent
    bf_channel = int(params["bf_channel_index"])
    bf_by_tp = {_timepoint(f): f for f in input_dir.glob(f"*_C{bf_channel}_T*.tif")}
    first, last = min(bf_by_tp), max(bf_by_tp)
    bf_wanted = sorted({i for t in wanted for i in clamped_frame_indices(t, temporal_context, first, last)})
    absent = [t for t in bf_wanted if t not in bf_by_tp]
    if absent:
        raise ValueError(f"Brightfield timepoint(s) {absent} are missing from {input_dir}.")

    tracked_by_tp: dict[int, Path] = {}
    divisions: list[tuple[int, int, str]] = []
    if tracks_dir is not None:
        tracks_dir = Path(tracks_dir)
        tracks_record = tracks_dir / "tracking_data.json"
        if not tracks_record.is_file():
            raise ValueError(f"{tracks_dir} has no tracking_data.json: pass the position's tracked folder.")
        tracked_by_tp = {_timepoint(f): f for f in tracks_dir.glob("*_tracked.tif")}
        absent = [t for t in wanted if t not in tracked_by_tp]
        if absent:
            raise ValueError(f"{tracks_dir} has no tracked mask for timepoint(s) {absent}.")
        for t in wanted:
            target = by_tp[t].target_path
            with tifffile.TiffFile(str(tracked_by_tp[t])) as mask_tif, tifffile.TiffFile(str(target)) as target_tif:
                mask_shape, target_shape = mask_tif.series[0].shape, target_tif.series[0].shape
            if mask_shape != target_shape:
                raise ValueError(
                    f"{tracked_by_tp[t].name} is {mask_shape} and its target {target.name} is {target_shape}: the "
                    "tracks are not of this position's crop."
                )
        tracks_json = json.loads(tracks_record.read_text(encoding="utf-8"))["tracks"]
        # The tracker records each nucleus under its mask file's _T number, so every timepoint names a mask here.
        strangers = sorted(
            {int(e["timepoint"]) for entries in tracks_json.values() for e in entries} - set(tracked_by_tp)
        )
        if strangers:
            raise ValueError(
                f"tracking_data.json names timepoint(s) {strangers[:5]} that have no *_tracked.tif in {tracks_dir}: "
                "the record and the masks are not of one tracking run."
            )
        wanted_set = set(wanted)
        divisions = [(track_id, t, phase) for track_id, t, phase in division_objects(tracks_json) if t in wanted_set]

    target_dir = by_tp[wanted[0]].target_path.parent.parent
    target_folder = target_dir.name
    preprocessed = output / "preprocessed"
    dim_factors: dict[int, float] = {}

    def write_input(t: int) -> None:
        src = bf_by_tp[t]
        dst = preprocessed / input_dir.parent.name / scene / src.name
        if dim_to_mean is None and z_factor is None:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return
        volume = tifffile.imread(str(src))
        if dim_to_mean is not None:
            f = dim_factor_for_mean(volume, dim_to_mean, camera)
            volume = dim_volume(volume, f, np.random.default_rng([*dim_seed, t]), camera)
            dim_factors[t] = f
        _write_stack(dst, resample_intensity(volume, z_factor))

    def write_target(t: int) -> None:
        src = by_tp[t].target_path
        dst = preprocessed / target_folder / scene / src.name
        if z_factor is None:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        else:
            _write_stack(dst, resample_intensity(tifffile.imread(str(src)), z_factor))

    def write_mask(t: int) -> None:
        dst = output / "segmented" / f"{target_folder}_3d_flows" / scene / f"{by_tp[t].target_path.stem}_cp_masks.tif"
        _write_stack(dst, resample_labels(tifffile.imread(str(tracked_by_tp[t])), z_factor))

    jobs = [(write_input, t) for t in bf_wanted] + [(write_target, t) for t in wanted]
    if tracks_dir is not None:
        jobs += [(write_mask, t) for t in wanted]
    failed = threading.Event()

    def write_unless_failed(write: Callable[[int], None], t: int) -> None:
        """Run one frame's write, unless a frame has already failed: no frame starts writing after a failure."""
        if failed.is_set():
            return
        try:
            write(t)
        except BaseException:
            failed.set()
            raise

    output.mkdir(parents=True, exist_ok=True)
    try:
        _write_params(params_csv, output, model_voxel_z_um if z_factor is not None else None)
        _copy_alignment_provenance(target_dir, preprocessed / target_folder, scene)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for future in [pool.submit(write_unless_failed, fn, t) for fn, t in jobs]:
                future.result()
        if tracks_dir is not None:
            table = output / "classifier_predictions" / DIVISIONS_FOLDER / "predictions.csv"
            table.parent.mkdir(parents=True, exist_ok=True)
            with table.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["object_id", "timepoint", "predicted_class", "scene_id", "confidence"])
                writer.writerows([track_id, t, phase, scene, 1.0] for track_id, t, phase in divisions)
        result = LabelFreeProjectResult(
            output_dir=output,
            scene=scene,
            timepoints=wanted,
            z_factor=z_factor,
            n_inputs=len(bf_wanted),
            n_targets=len(wanted),
            n_masks=len(wanted) if tracks_dir is not None else 0,
            n_division_objects=len(divisions),
            dim_factors=dict(sorted(dim_factors.items())),
        )
        record = {
            **asdict(result),
            "output_dir": str(output),
            "source_project": str(source),
            "compartment": compartment,
            "fl_folder": target_folder,
            "model_voxel_z_um": model_voxel_z_um,
            "temporal_context": temporal_context,
            "tracks_dir": None if tracks_dir is None else str(tracks_dir),
            "dim_to_mean": dim_to_mean,
            "camera": None if camera is None else camera._asdict(),
            "dim_seed": list(dim_seed) if dim_to_mean is not None else None,
        }
        (output / RECORD_NAME).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    except BaseException:
        # The folder held nothing before this call, so everything in it is a part-built project: a rerun must not
        # find it, and a trainer must not be pointed at it.
        shutil.rmtree(output, ignore_errors=True)
        raise

    logger.info(
        "Label-free training project %s: position %s, %d target frame(s), %d brightfield frame(s), %d mask(s), "
        "%d division object(s)%s%s.",
        output,
        scene,
        result.n_targets,
        result.n_inputs,
        result.n_masks,
        result.n_division_objects,
        "" if z_factor is None else f", z resampled by {z_factor:g}",
        "" if dim_to_mean is None else f", brightfield dimmed to a mid-plane mean of {dim_to_mean:g}",
    )
    return result
