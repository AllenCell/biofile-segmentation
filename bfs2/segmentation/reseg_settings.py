"""Settings for re-segmenting one object, and whether that is possible at all.

Interactive re-segmentation is a retry loop: the pipeline's defaults are what
already failed to split the object, so the reviewer needs to change them and try
again. These are the knobs that decide whether an object splits, gathered into
one place that can be read from a params CSV, edited live, and written back.

Pure: no cupy, no cellpose, no Qt. :func:`reseg_availability` reports whether the
GPU stack is importable *without* importing it, which is what lets the review
window disable a button instead of discovering the problem at click time.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass, field, replace
from typing import Any

from bfs2.types.requests import BOUNDARY_MODES, as_literal

logger = logging.getLogger(__name__)


def _as_float(params: dict[str, Any], key: str, default: float) -> float:
    """A CSV value that is present but blank must fall back, not crash float("")."""
    value = params.get(key)
    if value is None or str(value).strip() == "":
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        logger.debug(f"Could not read {key}={value!r} as a number; using {default}")
        return float(default)


def _as_int(params: dict[str, Any], key: str, default: int) -> int:
    return int(_as_float(params, key, float(default)))


def _as_bool(params: dict[str, Any], key: str, default: bool) -> bool:
    value = params.get(key)
    if value is None or str(value).strip() == "":
        return bool(default)
    return str(value).strip().lower() in ("1", "true", "yes", "on", "t", "y")


def _as_str(params: dict[str, Any], key: str, default: str = "") -> str:
    value = params.get(key)
    return default if value is None or str(value).strip() == "" else str(value).strip()


@dataclass(frozen=True)
class RoleSettings:
    """Cellpose eval settings for one compartment: ``nuclei`` or ``cell``.

    Split per role because the two are segmented with different models and
    different thresholds, and a merged object is retried against whichever one
    produced it. The names match the orchestrator's ``seg_<role>_*`` keys so a
    value tuned here means the same thing in the pipeline.
    """

    model: str = ""
    flow_threshold: float = 0.0
    cellprob_threshold: float = 0.0
    min_size: int = 1000
    # Anisotropic smoothing, z and xy separately. Cellpose takes either a scalar
    # or [z, y, x]; which one it gets is decided by flow3d_smooth() below.
    flow3d_smooth_z: float = 1.5
    flow3d_smooth_xy: float = 1.5
    niter: int = 0
    normalize: bool = True

    def flow3d_smooth(self) -> float | list[float]:
        """``0``, a scalar, or ``[z, y, x]`` -- the orchestrator's own rule.

        Reproduced rather than reinvented: cellpose validates this argument and
        an isotropic pair sent as a list is not the same call as the scalar the
        pipeline makes, so the two would diverge on identical settings.
        """
        z, xy = float(self.flow3d_smooth_z), float(self.flow3d_smooth_xy)
        if z == 0 and xy == 0:
            return 0
        if z == xy:
            return z
        return [z, xy, xy]

    def eval_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for the re-segmentation eval.

        Note ``flow3D_smooth``'s capital D -- the callee's spelling, and this is
        the only place the mapping lives so it cannot be got wrong twice.
        """
        return {
            "flow_threshold": self.flow_threshold,
            "cellprob_threshold": self.cellprob_threshold,
            "min_size": self.min_size,
            "flow3D_smooth": self.flow3d_smooth(),
            "niter": self.niter,
            "normalize": self.normalize,
        }

    @classmethod
    def from_params(cls, params: dict[str, Any] | None, role: str) -> RoleSettings:
        """Seed one role from a processing_parameters.csv-shaped dict.

        Nuclei read the ``seg_reseg_*`` overrides, which exist precisely because
        re-segmenting a merged object wants more permissive values than primary
        segmentation did -- those are what produced the merge. The keys without
        a ``seg_reseg_*`` equivalent (model, niter, normalize) fall back to the
        role's primary settings, and the cell role reads its primary settings
        throughout, there being no cell-specific re-segmentation keys.
        """
        params = params or {}
        if role == "cell":
            return cls(
                model=_as_str(params, "seg_model_cyto"),
                flow_threshold=_as_float(params, "seg_cell_flow_threshold", 0.0),
                cellprob_threshold=_as_float(params, "seg_cell_cellprob_threshold", 0.0),
                min_size=_as_int(params, "seg_cell_min_size", 2000),
                flow3d_smooth_z=_as_float(params, "seg_cell_flow3d_smooth_z", 3.0),
                flow3d_smooth_xy=_as_float(params, "seg_cell_flow3d_smooth_xy", 0.0),
                niter=_as_int(params, "seg_cell_niter", 0),
                normalize=_as_bool(params, "seg_cell_normalize", True),
            )
        # The scalar seg_reseg_flow3d_smooth seeds BOTH axes, so the default
        # stays the isotropic 1.5 the pipeline has always used rather than
        # silently becoming anisotropic the moment the field is split in two.
        smooth = _as_float(params, "seg_reseg_flow3d_smooth", 1.5)
        return cls(
            model=_as_str(params, "seg_model_nuc"),
            flow_threshold=_as_float(params, "seg_reseg_flow_threshold", 0.0),
            cellprob_threshold=_as_float(params, "seg_reseg_cellprob_threshold", 0.0),
            min_size=_as_int(params, "seg_reseg_min_size", 1000),
            flow3d_smooth_z=_as_float(params, "seg_reseg_flow3d_smooth_z", smooth),
            flow3d_smooth_xy=_as_float(params, "seg_reseg_flow3d_smooth_xy", smooth),
            niter=_as_int(params, "seg_nuclei_niter", 0),
            normalize=_as_bool(params, "seg_nuclei_normalize", True),
        )


@dataclass(frozen=True)
class ResegSettings:
    """Everything that changes whether a merged object splits, and how.

    Defaults equal ``eval_3d_flows_for_resegmentation``'s own, so constructing
    one with no arguments reproduces the pipeline's behaviour exactly.
    """

    # Cellpose eval, per compartment.
    nuclei: RoleSettings = field(default_factory=lambda: RoleSettings.from_params({}, "nuclei"))
    cell: RoleSettings = field(default_factory=lambda: RoleSettings.from_params({}, "cell"))
    # Which compartments a run re-segments. Both at once is what makes the
    # crop-pair harmonisation below meaningful.
    roles: tuple[str, ...] = ("nuclei",)
    batch_size: int = 16

    # Harmonisation of the split fragments, nuclei against cells. Only coherent
    # when both roles ran; see harmonize_crop_pair for why it is confined to the
    # crop.
    harmonize: bool = False
    relabel_mode: str = "cell_by_nuclei"
    boundary_mode: str = "none"
    keep_unmatched: bool = False

    # Z/XY anisotropy. Normally resolved from the voxel size, but a run whose
    # metadata is wrong needs the same explicit override the segment step has,
    # and getting it wrong silently corrupts 3D segmentation rather than failing.
    anisotropy_override: bool = False
    anisotropy_override_value: float = 1.0

    # Reintegration.
    padding: tuple[int, int, int] = (1, 1, 1)
    min_overlap_ratio: float = 0.5

    # Merge detection, for scoring the object before the split and its fragments
    # after. Same defaults and same keys as the segment step's detector, so a
    # score shown here means what it means there.
    score_merges: bool = True
    merged_volume_threshold: float = 2.0
    merged_z_peak_threshold: int = 2
    merged_score_threshold: float = 0.4

    # Crop preprocessing, reusing the existing seg_crop_* keys — no synonyms.
    crop_enable: bool = True
    crop_normalize: bool = True
    crop_norm3d: bool = True
    crop_invert: bool = False
    crop_percentile_low: float = 1.0
    crop_percentile_high: float = 90.0
    crop_smooth_radius: float = 1.0
    crop_sharpen_radius: float = 0.0
    crop_tile_norm_blocksize: float = 0.0

    @classmethod
    def from_params(cls, params: dict[str, Any] | None) -> ResegSettings:
        """Read a processing_parameters.csv-shaped dict.

        Reproduces one non-obvious rule from the orchestrator: the shipped CSV
        carries ``seg_crop_smooth_radius="0"``, a *present* value, so an ordinary
        read returns 0.0 and silently drops the smoothing that the merge path
        expects. Zero means unset here too, falling back to
        ``seg_merged_smoothing_sigma``; only a positive value is an override.
        A GUI that read it plainly would produce different splits from the
        pipeline with the same settings on screen.
        """
        params = params or {}
        smoothing_sigma = _as_float(params, "seg_merged_smoothing_sigma", 1.0)
        crop_smooth_radius = _as_float(params, "seg_crop_smooth_radius", smoothing_sigma)
        if crop_smooth_radius <= 0:
            crop_smooth_radius = smoothing_sigma

        padding_raw = str(params.get("seg_merged_padding") or "1,1,1")
        try:
            parts = tuple(int(float(p)) for p in padding_raw.split(",") if p.strip())
            padding = parts if len(parts) == 3 else (1, 1, 1)
        except (TypeError, ValueError):
            logger.debug(f"Could not read seg_merged_padding={padding_raw!r}; using (1, 1, 1)")
            padding = (1, 1, 1)

        return cls(
            nuclei=RoleSettings.from_params(params, "nuclei"),
            cell=RoleSettings.from_params(params, "cell"),
            batch_size=_as_int(params, "seg_reseg_batch_size", 16),
            anisotropy_override=_as_bool(params, "seg_anisotropy_override", False),
            anisotropy_override_value=_as_float(params, "seg_anisotropy_override_value", 1.0),
            relabel_mode=_as_str(params, "seg_relabel_mode", "cell_by_nuclei"),
            boundary_mode=as_literal(
                _as_str(params, "seg_boundary_mode", "none"), BOUNDARY_MODES, field="boundary_mode"
            ),
            keep_unmatched=_as_bool(params, "seg_keep_unmatched", False),
            padding=padding,  # type: ignore[arg-type]
            min_overlap_ratio=_as_float(params, "seg_merged_min_overlap_ratio", 0.5),
            merged_volume_threshold=_as_float(params, "seg_merged_volume_threshold", 2.0),
            merged_z_peak_threshold=_as_int(params, "seg_merged_z_peak_threshold", 2),
            merged_score_threshold=_as_float(params, "seg_merged_score_threshold", 0.4),
            crop_enable=_as_bool(params, "seg_enable_crop_preprocessing", True),
            crop_normalize=_as_bool(params, "seg_crop_normalize", True),
            crop_norm3d=_as_bool(params, "seg_crop_norm3d", True),
            crop_invert=_as_bool(params, "seg_crop_invert", False),
            crop_percentile_low=_as_float(params, "seg_crop_percentile_low", 1.0),
            crop_percentile_high=_as_float(params, "seg_crop_percentile_high", 90.0),
            crop_smooth_radius=crop_smooth_radius,
            crop_sharpen_radius=_as_float(params, "seg_crop_sharpen_radius", 0.0),
            crop_tile_norm_blocksize=_as_float(params, "seg_crop_tile_norm_blocksize", 0.0),
        )

    def to_params(self) -> dict[str, str]:
        """CSV rows for the settings that split this object.

        So a value found by trial and error in the GUI can be pasted into the
        project's parameters and re-run over the whole dataset, rather than
        living only in the reviewer's head.
        """
        return {
            # The models too: a review session that found the right weights for
            # a compartment has found the most consequential setting of the lot,
            # and to_params exists so a finding can be pasted back into the CSV.
            "seg_model_nuc": str(self.nuclei.model),
            "seg_model_cyto": str(self.cell.model),
            "seg_reseg_flow_threshold": str(self.nuclei.flow_threshold),
            "seg_reseg_cellprob_threshold": str(self.nuclei.cellprob_threshold),
            "seg_reseg_min_size": str(self.nuclei.min_size),
            "seg_reseg_flow3d_smooth_z": str(self.nuclei.flow3d_smooth_z),
            "seg_reseg_flow3d_smooth_xy": str(self.nuclei.flow3d_smooth_xy),
            "seg_nuclei_niter": str(self.nuclei.niter),
            "seg_nuclei_normalize": str(self.nuclei.normalize),
            "seg_cell_flow_threshold": str(self.cell.flow_threshold),
            "seg_cell_cellprob_threshold": str(self.cell.cellprob_threshold),
            "seg_cell_min_size": str(self.cell.min_size),
            "seg_cell_flow3d_smooth_z": str(self.cell.flow3d_smooth_z),
            "seg_cell_flow3d_smooth_xy": str(self.cell.flow3d_smooth_xy),
            "seg_cell_niter": str(self.cell.niter),
            "seg_cell_normalize": str(self.cell.normalize),
            "seg_anisotropy_override": str(self.anisotropy_override),
            "seg_anisotropy_override_value": str(self.anisotropy_override_value),
            "seg_relabel_mode": str(self.relabel_mode),
            "seg_boundary_mode": str(self.boundary_mode),
            "seg_keep_unmatched": str(self.keep_unmatched),
            "seg_reseg_batch_size": str(self.batch_size),
            "seg_merged_padding": ",".join(str(p) for p in self.padding),
            "seg_merged_min_overlap_ratio": str(self.min_overlap_ratio),
            "seg_enable_crop_preprocessing": str(self.crop_enable),
            "seg_crop_normalize": str(self.crop_normalize),
            "seg_crop_norm3d": str(self.crop_norm3d),
            "seg_crop_invert": str(self.crop_invert),
            "seg_crop_percentile_low": str(self.crop_percentile_low),
            "seg_crop_percentile_high": str(self.crop_percentile_high),
            "seg_crop_smooth_radius": str(self.crop_smooth_radius),
            "seg_crop_sharpen_radius": str(self.crop_sharpen_radius),
            "seg_crop_tile_norm_blocksize": str(self.crop_tile_norm_blocksize),
        }

    def resolve_anisotropy(self, default: float) -> float:
        """The Z/XY ratio a run should use.

        ``default`` is what the launcher computed from the voxel size; the
        override wins when set, exactly as ``seg_anisotropy_override`` does in
        the segment step. A wrong ratio does not fail, it quietly distorts the
        3D flows, so it is worth being able to see and set.
        """
        return float(self.anisotropy_override_value) if self.anisotropy_override else float(default)

    def role(self, role: str) -> RoleSettings:
        """The settings for one compartment."""
        return self.cell if role == "cell" else self.nuclei

    def eval_kwargs(self, role: str = "nuclei") -> dict[str, Any]:
        """Keyword arguments for ``eval_3d_flows_for_resegmentation``.

        Defaults to nuclei: the segment step's merge re-segmentation splits
        nuclei, so an unqualified call there keeps meaning what it meant.
        """
        return self.role(role).eval_kwargs()

    def crop_preprocess_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``preprocess_merged_nucleus_crop`` (note ``norm3D``)."""
        return {
            "enable": self.crop_enable,
            "normalize": self.crop_normalize,
            "norm3D": self.crop_norm3d,
            "invert": self.crop_invert,
            "percentile": (self.crop_percentile_low, self.crop_percentile_high),
            "smooth_radius": self.crop_smooth_radius,
            "sharpen_radius": self.crop_sharpen_radius,
            "tile_norm_blocksize": self.crop_tile_norm_blocksize,
        }

    def with_values(self, **kwargs: Any) -> ResegSettings:
        """A copy with some fields changed — the GUI's retry loop."""
        return replace(self, **kwargs)

    def with_role(self, role: str, **kwargs: Any) -> ResegSettings:
        """A copy with one compartment's eval settings changed."""
        updated = replace(self.role(role), **kwargs)
        # dict[str, Any]: the key is computed, so the literal types as
        # dict[str, RoleSettings] and matches none of the other fields.
        role_update: dict[str, Any] = {"cell" if role == "cell" else "nuclei": updated}
        return replace(self, **role_update)


@dataclass(frozen=True)
class ResegAvailability:
    """Whether re-segmentation can run, and what is missing if not."""

    available: bool
    missing: tuple[str, ...] = ()
    reason: str = ""


def reseg_availability(require_gpu: bool = True) -> ResegAvailability:
    """Report whether re-segmentation is possible, without importing the stack.

    This exists because every layer beneath it fails *silently*:
    ``detect_merged_nuclei_gpu`` returns ``[]``,
    ``create_merged_nucleus_crop_gpu`` returns ``(None, None, None)`` and
    ``integrate_resegmented_results_gpu`` returns the mask unchanged — each from
    an ``except`` that also catches a missing CuPy. Without this check, "CuPy is
    not installed" and "this object does not need splitting" are the same result,
    and a reviewer would conclude the mask was fine.

    ``importlib.util.find_spec`` rather than a real import: importing CuPy costs
    seconds and allocates a CUDA context, which a review session that never
    re-segments should not pay.
    """

    def _absent(name: str) -> bool:
        # find_spec imports parent packages, so a half-installed dependency
        # raises here rather than returning None. Unimportable is unusable.
        try:
            return importlib.util.find_spec(name) is None
        except (ImportError, ValueError) as exc:
            logger.debug(f"Probing {name} raised {exc!r}; treating it as unavailable")
            return True

    missing = [name for name in ("cupy", "cellpose") if _absent(name)]
    if missing:
        return ResegAvailability(
            available=False,
            missing=tuple(missing),
            reason=f"Re-segmentation needs {' and '.join(missing)}, which {'are' if len(missing) > 1 else 'is'} not installed",
        )
    if require_gpu:
        try:
            import cupy

            if int(cupy.cuda.runtime.getDeviceCount()) < 1:
                return ResegAvailability(
                    available=False,
                    missing=("gpu",),
                    reason="Re-segmentation needs a CUDA device; CuPy reports none",
                )
        except Exception as exc:  # noqa: BLE001 - a broken CuPy is as unusable as a missing one
            return ResegAvailability(
                available=False,
                missing=("gpu",),
                reason=f"Re-segmentation needs a working CuPy/CUDA install: {exc}",
            )
    return ResegAvailability(available=True)
