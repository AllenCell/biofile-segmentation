"""Re-segment one reviewed object, propose the result, write it only on approval.

Wraps :func:`tracker_merge_correction.correct_merged_mask` for interactive use.
Three properties matter and none of them come for free:

* **Nothing is written until a human accepts.** Re-segmenting with new settings
  is an experiment, and an experiment must not damage the run's masks.
* **A failure is reported, never mistaken for "nothing to fix".** Every layer
  underneath returns an empty result on a missing CuPy, a GPU OOM or a bad crop,
  so a zero-split outcome is only trustworthy once those are ruled out.
* **The full-resolution saved mask is the coordinate space.** The in-pipeline
  driver works on the downsampled, ROI-cropped volume and its bounding boxes are
  meaningless against ``*_cp_masks.tif``.

Path arithmetic here is pure and tested; the GPU call is not.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.segmentation.reseg_settings import ResegSettings
from bfs2.segmentation.tracker_merge_correction import (
    _find_frame_file,
    intensity_variant_from_segmented,
)

logger = logging.getLogger(__name__)

MASK_SUFFIX = "_cp_masks.tif"
OUTPUT_SUFFIX = "_mergecorrected"


@dataclass(frozen=True)
class ResegTarget:
    """The files one re-segmentation reads and would write."""

    scene: str
    timepoint: int
    label_id: int
    mask_path: Path
    volume_path: Path
    output_path: Path
    # "nuclei" or "cell". Which model runs, and -- through the channel token --
    # which of the two *_cp_masks.tif files in the scene directory is read.
    role: str = "nuclei"


@dataclass
class ResegProposal:
    """A candidate correction, held in memory until it is approved."""

    target: ResegTarget
    original: np.ndarray
    corrected: np.ndarray
    n_split: int
    new_ids: list[int]
    settings: ResegSettings
    # Merge-detection scores for the object before the split and for each
    # fragment after it. Empty when scoring was off or unavailable.
    score_before: dict[str, Any] = field(default_factory=dict)
    scores_after: dict[int, dict[str, Any]] = field(default_factory=dict)
    # Voxels changed by crop-pair harmonisation; 0 when it did not run.
    harmonized: int = 0

    @property
    def succeeded(self) -> bool:
        return self.n_split > 0 and bool(self.new_ids)


def resolve_reseg_target(
    project_root: str | Path,
    segmented_variant: str,
    scene: str,
    storage_timepoint: int,
    object_id: int,
    mask_suffix: str = MASK_SUFFIX,
    output_suffix: str = OUTPUT_SUFFIX,
    role: str = "nuclei",
) -> ResegTarget | None:
    """Locate the mask and matching intensity volume for one object.

    Returns None when either is missing, so the caller can name the path it
    looked for. Guessing a nearby file would re-segment the wrong timepoint and
    write a plausible-looking mask over nothing in particular.

    ``role`` (``"nuclei"`` or ``"cell"``) picks the channel. Both roles' masks
    are ``*_cp_masks.tif`` in the same scene directory and both roles'
    intensity volumes are ``*.tif`` in the same preprocessed directory, so
    without a channel token this resolves whichever sorts first regardless of
    which model is about to run -- reading the cell mask and splitting it with
    the nuclei model, and never saying so.
    """
    root = Path(project_root)
    mask_dir = root / "segmented" / segmented_variant / scene
    volume_dir = root / "preprocessed" / intensity_variant_from_segmented(segmented_variant) / scene

    token = role_channel_token(root, role)
    mask_path = _find_frame_file(mask_dir, storage_timepoint, mask_suffix, token)
    volume_path = _find_frame_file(volume_dir, storage_timepoint, ".tif", token)
    if mask_path is None:
        logger.warning(f"No {role} mask for T{storage_timepoint:04d} in {mask_dir} (channel token {token or 'any'})")
        return None
    if volume_path is None:
        logger.warning(
            f"No {role} intensity volume for T{storage_timepoint:04d} in {volume_dir} (channel token {token or 'any'})"
        )
        return None

    return ResegTarget(
        scene=scene,
        timepoint=int(storage_timepoint),
        label_id=int(object_id),
        mask_path=mask_path,
        volume_path=volume_path,
        output_path=root / "segmented" / f"{segmented_variant}{output_suffix}" / scene / mask_path.name,
        role=role,
    )


def derive_project_paths(mask_dir: str | Path | None) -> tuple[Path | None, str]:
    """``(project_root, segmented_variant)`` inferred from a mask directory.

    The reviewer is already given ``--mask_dir`` so it can open a tile in
    napari, and that path spells out both of the values re-segmentation needs:
    it is ``<project_root>/segmented/<variant>`` (or one level deeper, a scene
    folder inside it). Requiring the same two facts to be repeated as
    ``--project_root`` and ``--segmented_variant`` is why the panel came up
    disabled saying "pass --project_root ..." for anyone who had supplied a
    mask directory and reasonably assumed that was enough.

    Returns ``(None, "")`` when the path does not have the expected shape,
    rather than guessing -- a wrong root writes corrected masks somewhere
    unrelated.
    """
    if not mask_dir:
        return None, ""
    path = Path(mask_dir).expanduser()
    # <root>/segmented/<variant> or <root>/segmented/<variant>/<scene>
    for candidate in (path, path.parent):
        if candidate.parent.name == "segmented" and candidate.name:
            root = candidate.parent.parent
            logger.info(f"Derived project_root={root} and segmented_variant={candidate.name} from {mask_dir}")
            return root, candidate.name
    logger.info(
        f"Could not derive a project root from {mask_dir}: expected "
        f"<project_root>/segmented/<variant>[/<scene>]. Pass --project_root and "
        f"--segmented_variant to enable re-segmentation."
    )
    return None, ""


def role_channel_token(project_root: Path, role: str) -> str:
    """The ``"_C<n>_"`` filename token for ``"nuclei"`` or ``"cell"``.

    Delegates to ``channel_utils.resolve_compartment_channel_token``, which is
    where the compartment-to-channel-index rule already lives; duplicating it
    would let the two disagree about which channel the nuclei are on. Returns
    ``""`` when the project carries no such parameter, which keeps the previous
    first-match behaviour rather than resolving nothing at all.
    """
    from bfs2.segmentation.channel_utils import resolve_compartment_channel_token

    try:
        token = resolve_compartment_channel_token(Path(project_root), role)
    except Exception as exc:  # noqa: BLE001 - an unreadable CSV must not stop a review
        logger.debug(f"Could not resolve the {role} channel token: {exc}")
        return ""
    if not token:
        logger.warning(
            f"No channel index configured for {role!r}; re-segmentation will use whichever "
            f"*_cp_masks.tif sorts first, which may be the other compartment"
        )
    return token


def merge_scores(
    volume: np.ndarray,
    mask: np.ndarray,
    ids: list[int],
    settings: ResegSettings,
) -> dict[int, dict[str, Any]]:
    """Merge-detection scores for ``ids``, keyed by object id.

    Run against the **full** mask, never a crop: ``normalized_volume`` is the
    object's size over the median object's size, so on a crop holding one
    object the median is that object, the ratio is 1.0 by construction, and
    nothing is ever flagged. The population basis has to be the same one the
    segment step used or the numbers are not comparable to it.

    ``report_all=True`` so an object that falls *short* of the thresholds still
    comes back with its score. That is the case worth seeing: it is how you
    tell a threshold that is too tight from one that is too loose.

    Returns ``{}`` rather than raising when the GPU stack is missing -- the
    scores annotate a re-segmentation, they are not what it depends on.
    """
    wanted = {int(i) for i in ids}
    if not wanted:
        return {}
    try:
        from bfs2.segmentation.merge_detection import detect_merged_nuclei_gpu

        records = detect_merged_nuclei_gpu(
            volume,
            mask,
            merged_volume_threshold=settings.merged_volume_threshold,
            merged_z_peak_threshold=settings.merged_z_peak_threshold,
            merged_score_threshold=settings.merged_score_threshold,
            merged_smoothing_sigma=settings.crop_smooth_radius,
            report_all=True,
        )
    except Exception as exc:  # noqa: BLE001 - a score is an annotation, not the result
        logger.warning(f"Could not score merges: {exc}")
        return {}

    found = {int(r["obj_id"]): r for r in records if int(r.get("obj_id", -1)) in wanted}
    missing = sorted(wanted - set(found))
    if missing:
        # Not an error: the detector pre-filters candidates, so an object that
        # is nowhere near merged is never scored at all. Saying so beats a
        # silently absent row that reads as "score 0".
        logger.info(f"No merge score for {missing} (not a detection candidate at these thresholds)")
    return found


def describe_merge_scores(proposal: ResegProposal) -> str:
    """The before/after scores as one line, for the log and the status bar."""
    before = proposal.score_before
    if not before and not proposal.scores_after:
        return ""
    if before:
        head = (
            f"merge score before: {float(before['merge_score']):.2f} "
            f"(vol {float(before['normalized_volume']):.2f}x median, "
            f"peaks {before['z_stats']['peak_count']}, "
            f"flagged={bool(before.get('is_merged'))})"
        )
    else:
        head = "merge score before: not a detection candidate"
    if not proposal.scores_after:
        return f"{head}; after: no fragment was a candidate"
    after = ", ".join(
        f"{obj_id}:{float(rec['merge_score']):.2f}{'*' if rec.get('is_merged') else ''}"
        for obj_id, rec in sorted(proposal.scores_after.items())
    )
    return f"{head}; after: {after} (* still flagged as merged)"


def propose_resegmentation(
    target: ResegTarget,
    settings: ResegSettings,
    model: Any,
    *,
    anisotropy: float,
    gpu_device: int | None = 0,
) -> ResegProposal:
    """Re-segment one object and return the candidate. Writes nothing.

    Raises when the object is not in the mask — that is a label-space mismatch
    (a tracked id used against a segmented mask, or the wrong timepoint) and must
    be loud, because every other failure mode here is silent.
    """
    import tifffile

    from bfs2.segmentation.tracker_merge_correction import correct_merged_mask

    mask = np.asarray(tifffile.imread(str(target.mask_path)))
    volume = np.asarray(tifffile.imread(str(target.volume_path)))
    if not np.any(mask == target.label_id):
        raise ValueError(
            f"Object {target.label_id} is not in {target.mask_path.name}. "
            f"Re-segmentation works on the segmented masks, so the id must be a "
            f"*_cp_masks.tif label rather than a tracked one."
        )

    corrected, n_split, new_ids = correct_merged_mask(
        mask.copy(),
        volume,
        [target.label_id],
        model,
        anisotropy=anisotropy,
        gpu_device=gpu_device,
        padding=settings.padding,
        min_overlap_ratio=settings.min_overlap_ratio,
        reseg_batch_size=settings.batch_size,
        crop_preprocess_kwargs=settings.crop_preprocess_kwargs() if settings.crop_enable else None,
        eval_kwargs=settings.eval_kwargs(target.role),
    )
    corrected = np.asarray(corrected)
    proposal = ResegProposal(
        target=target,
        original=mask,
        corrected=corrected,
        n_split=int(n_split),
        new_ids=[int(i) for i in new_ids],
        settings=settings,
    )
    if settings.score_merges:
        # Before on the original mask, after on the corrected one, both against
        # their own full-mask population. A split that leaves its fragments
        # still scoring above the threshold means the detector's rule -- not
        # the split -- is what needs adjusting.
        before = merge_scores(volume, mask, [target.label_id], settings)
        proposal.score_before = before.get(int(target.label_id), {})
        if proposal.new_ids:
            proposal.scores_after = merge_scores(volume, corrected, proposal.new_ids, settings)
        logger.info(f"Object {target.label_id}: {describe_merge_scores(proposal) or 'no merge scores available'}")
    if not proposal.succeeded:
        role = settings.role(target.role)
        logger.warning(
            f"Re-segmenting {target.role} object {target.label_id} produced no split "
            f"(flow_threshold={role.flow_threshold}, "
            f"cellprob_threshold={role.cellprob_threshold}, min_size={role.min_size})"
        )
    return proposal


def harmonize_crop_pair(
    nuclei_mask: np.ndarray,
    cell_mask: np.ndarray,
    bbox: tuple[int, int, int, int, int, int],
    settings: ResegSettings,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Harmonise the split fragments inside ``bbox`` only. Returns the two masks
    and how many voxels changed.

    Confined to the crop, and with ``ensure_sequential=False``, for one reason
    that matters more than everything else this function does:
    ``harmonize_nuclei_cell_masks_fast`` renumbers objects, and
    ``ensure_sequential=True`` renumbers **every object in the volume**. The
    annotation set is keyed on ``object_id``, so a whole-volume relabel would
    silently repoint every annotation in the timepoint at a different cell --
    losing exactly the training data this review loop exists to build. Matching
    the newly split nuclei against the newly split cells is what was asked for;
    renumbering their neighbours is not.

    Ids inside the box are still rewritten -- that is what harmonisation is --
    so this runs on fragments the reviewer is about to approve, not on
    established objects.
    """
    from bfs2.segmentation.orchestrator import harmonize_nuclei_cell_masks_fast

    z0, y0, x0, z1, y1, x1 = bbox
    box = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
    nuclei_crop = np.ascontiguousarray(nuclei_mask[box])
    cell_crop = np.ascontiguousarray(cell_mask[box])

    harmonized_nuclei, harmonized_cells = harmonize_nuclei_cell_masks_fast(
        nuclei_crop,
        cell_crop,
        relabel_mode=settings.relabel_mode,
        boundary_mode=settings.boundary_mode,
        keep_unmatched=settings.keep_unmatched,
        # Never True here. See the docstring: it renumbers the whole volume.
        ensure_sequential=False,
    )
    changed = int(np.count_nonzero(harmonized_nuclei != nuclei_crop) + np.count_nonzero(harmonized_cells != cell_crop))

    # Harmonisation can allocate ids above what the caller's dtype represents, and
    # numpy slice assignment casts unsafely -- a widened crop would wrap into the
    # full-volume mask, deleting one object and colliding the rest with ids 1..n.
    out_nuclei = nuclei_mask.astype(np.result_type(nuclei_mask.dtype, harmonized_nuclei.dtype))
    out_cells = cell_mask.astype(np.result_type(cell_mask.dtype, harmonized_cells.dtype))
    out_nuclei[box] = harmonized_nuclei
    out_cells[box] = harmonized_cells
    logger.info(
        f"Harmonised the crop pair ({settings.relabel_mode}, boundary={settings.boundary_mode}, "
        f"keep_unmatched={settings.keep_unmatched}): {changed} voxel(s) changed inside {bbox}"
    )
    return out_nuclei, out_cells, changed


def propose_resegmentation_pair(
    targets: dict[str, ResegTarget],
    settings: ResegSettings,
    models: dict[str, Any],
    *,
    anisotropy: float,
    gpu_device: int | None = 0,
) -> dict[str, ResegProposal]:
    """Re-segment one object in each requested compartment. Writes nothing.

    Each role is proposed independently -- a nuclei split that works is worth
    keeping even if the cell split does not -- and then, if both ran and
    harmonisation is on, the two are reconciled inside the object's bounding
    box so the new nuclei fragments and the new cell fragments carry matching
    ids.

    Returns the proposals by role. A role whose target is missing is absent
    from the result rather than silently substituted by the other one.
    """
    proposals: dict[str, ResegProposal] = {}
    for role in settings.roles:
        target = targets.get(role)
        if target is None:
            logger.warning(f"No {role} target resolved; that compartment was not re-segmented")
            continue
        model = models.get(role)
        if model is None:
            logger.warning(f"No {role} model available; that compartment was not re-segmented")
            continue
        proposals[role] = propose_resegmentation(target, settings, model, anisotropy=anisotropy, gpu_device=gpu_device)

    if not settings.harmonize:
        return proposals
    nuclei, cell = proposals.get("nuclei"), proposals.get("cell")
    if nuclei is None or cell is None:
        # Harmonisation matches one compartment against the other; with only one
        # of them re-segmented there is nothing to match against, and quietly
        # skipping would read as "harmonised".
        logger.warning(
            "Harmonisation skipped: it reconciles nuclei against cells and only "
            f"{sorted(proposals) or 'neither'} was re-segmented"
        )
        return proposals
    if not (nuclei.succeeded or cell.succeeded):
        logger.info("Harmonisation skipped: neither compartment split, so no fragments to reconcile")
        return proposals

    from bfs2.segmentation.tracker_merge_correction import bbox_from_label

    # The box comes from the ORIGINAL nuclei mask: the corrected one may hold
    # several fragments whose union is the same footprint, and the original is
    # what both compartments were cropped around.
    box = bbox_from_label(nuclei.original, nuclei.target.label_id)
    if box is None:
        logger.warning(f"Object {nuclei.target.label_id} has no footprint to harmonise within")
        return proposals

    nuclei.corrected, cell.corrected, changed = harmonize_crop_pair(nuclei.corrected, cell.corrected, box, settings)
    nuclei.harmonized = cell.harmonized = changed
    return proposals


def describe_proposal(proposal: ResegProposal) -> str:
    """What happened, phrased so a failure cannot read as a clean result."""
    target = proposal.target
    if proposal.succeeded:
        return (
            f"Object {target.label_id} split into {len(proposal.new_ids)} "
            f"({', '.join(str(i) for i in proposal.new_ids)})"
        )
    role = proposal.settings.role(target.role)
    return (
        f"Object {target.label_id} did not split with these {target.role} settings. "
        f"Try lowering cellprob_threshold (now {role.cellprob_threshold}) "
        f"or min_size (now {role.min_size})."
    )


def approve_resegmentation(proposal: ResegProposal) -> Path:
    """Write the corrected mask to the ``_mergecorrected`` sibling variant.

    Never over the original: the run's masks stay exactly as segmentation left
    them, and a correction that turns out wrong is a file to delete rather than a
    re-run to repeat. Same location and dtype as the batch merge-correction path,
    so both produce one consistent tree.
    """
    if not proposal.succeeded:
        raise ValueError(f"Refusing to write a re-segmentation that produced no split: {describe_proposal(proposal)}")
    import tifffile

    output = proposal.target.output_path
    output.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(output), proposal.corrected.astype(np.uint16), compression="lzw")
    logger.info(f"Wrote the corrected mask to {output}")
    return output
