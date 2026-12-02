"""Centralized voxel-sampling resolution for BFS2.

Pixel sampling (XY / Z µm per pixel) and the derived ``anisotropy_ratio``
(= ``voxel_z_um / voxel_xy_um``) drive Cellpose anisotropy and tracking
z_scale. Silent defaults like ``0.16`` / ``0.5`` / ``3.125`` produce
scientifically wrong segmentations and tracks while making the pipeline
appear to succeed.

This module is the single source of truth: every consumer of voxel sizes
or anisotropy_ratio must route through :func:`resolve_voxel_sampling`,
which raises :class:`ValueError` with an actionable message when neither
the params CSV nor the optional image metadata supplies values.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from bfs2.io.metadata_extractor import ImageMetadata


_PARAM_VOXEL_XY_KEYS: tuple[str, ...] = (
    "voxel_xy_um",
    "voxel_size_xy_um",
    "voxel_size_x_um",
    "pixel_size_xy",
    "pixel_xy",
)
_PARAM_VOXEL_Z_KEYS: tuple[str, ...] = (
    "voxel_z_um",
    "voxel_size_z_um",
    "voxel_size_z",
    "pixel_size_z",
    "pixel_z",
)
_PARAM_ANISOTROPY_KEYS: tuple[str, ...] = ("anisotropy_ratio",)


def _coerce_positive_float(value: Any) -> float | None:
    """Return ``value`` parsed as a finite, strictly positive float, or ``None``.

    Handles the BFS2 params CSV convention where missing values are ``""``,
    ``"None"``, or absent keys. Non-finite entries (``nan``/``inf``) count as
    missing rather than as a calibration: NaN silently defeats the ``<= 0``
    guard and infinity yields a zero/NaN anisotropy_ratio.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "none":
        return None
    try:
        parsed = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or parsed <= 0.0:
        return None
    return parsed


def _first_positive(mapping: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    """Return the first positive-float value found among ``keys`` in ``mapping``."""
    for k in keys:
        if k in mapping:
            v = _coerce_positive_float(mapping[k])
            if v is not None:
                return v
    return None


_MISSING_VOXEL_HELP = (
    "Pixel sampling is undefined. Voxel size (XY and Z, in µm) and the derived "
    "anisotropy_ratio (= voxel_z_um / voxel_xy_um) are required for accurate "
    "segmentation and tracking — silent defaults would produce scientifically "
    "wrong results.\n\n"
    "A value that is blank, non-numeric, non-positive, or non-finite "
    "(nan/inf) counts as undefined — replace any such entry with a finite "
    "positive number.\n\n"
    "Provide voxel sampling via one of:\n"
    "  - processing_parameters.csv: set voxel_xy_um and voxel_z_um (or "
    "anisotropy_ratio directly)\n"
    "  - GUI Load Data page: enter values explicitly when not auto-detected\n"
    "  - CLI flags: --voxel-xy-um and --voxel-z-um\n"
    "  - OME-XML metadata embedded in the source TIFFs "
    "(PhysicalSizeX/Y/Z tags)"
)


def resolve_voxel_sampling(
    params: dict[str, Any],
    image_metadata: ImageMetadata | None = None,
) -> tuple[float, float, float]:
    """Return ``(voxel_xy_um, voxel_z_um, anisotropy_ratio)`` or raise.

    Priority order:

    1. Explicit ``params`` values (CSV / GUI / CLI overrides). Both voxel
       and anisotropy_ratio are honored independently: if only voxel sizes
       are present, anisotropy_ratio is derived; if only anisotropy_ratio
       is present alongside ``voxel_xy_um``, ``voxel_z_um`` is derived.
    2. ``image_metadata`` voxel sizes when supplied (e.g. from an ND2/CZI
       extraction or an OME-XML-tagged TIFF folder).
    3. :class:`ValueError` — no silent defaults.

    The returned ``anisotropy_ratio`` is always equal to ``z/xy`` (consistent
    with the GUI Load Data page at
    ``bfs2/ui/streamlit_app/pages/load_data.py``).
    """
    voxel_xy = _first_positive(params, _PARAM_VOXEL_XY_KEYS)
    voxel_z = _first_positive(params, _PARAM_VOXEL_Z_KEYS)
    aniso = _first_positive(params, _PARAM_ANISOTROPY_KEYS)

    if (voxel_xy is None or voxel_z is None) and image_metadata is not None:
        meta_xy = _coerce_positive_float(getattr(image_metadata, "voxel_size_x_um", None))
        meta_z = _coerce_positive_float(getattr(image_metadata, "voxel_size_z_um", None))
        if voxel_xy is None:
            voxel_xy = meta_xy
        if voxel_z is None:
            voxel_z = meta_z

    if voxel_xy is not None and voxel_z is not None:
        return voxel_xy, voxel_z, voxel_z / voxel_xy

    if aniso is not None and voxel_xy is not None:
        return voxel_xy, voxel_xy * aniso, aniso

    raise ValueError(_MISSING_VOXEL_HELP)


def resolve_anisotropy_ratio(
    params: dict[str, Any],
    image_metadata: ImageMetadata | None = None,
    *,
    n_planes: int | None = None,
) -> float:
    """Return ``anisotropy_ratio`` only, raising on missing sampling.

    A caller that needs only the RATIO does not need absolute voxel sizes, so an
    explicit finite positive ``anisotropy_ratio`` is a complete answer on its own.
    ``resolve_voxel_sampling`` cannot accept one because it must return absolute
    sizes too, and requiring them here made the headless segmentation path
    unreachable: ``api.run_segmentation`` builds its orchestrator params from the
    request, which carries ``anisotropy`` but no voxel fields, so a project with
    a perfectly good ``anisotropy_ratio=1.0`` aborted with "Pixel sampling is
    undefined".

    This mirrors :func:`resolve_track_z_scale`, which has always had the
    fallback. Still never a silent 1.0 on a stack: a missing, blank, non-numeric,
    non-positive or non-finite ratio raises.

    ``n_planes=1`` (the input is a single plane) is the one exception. A 2-D image
    has no Z spacing to report and no Z neighbours for the ratio to scale, so it
    cannot change a 2-D segmentation or a frame-to-frame link; requiring it made
    every 2-D file fail with "Pixel sampling is undefined" unless the user typed a
    Z step the microscope never took. The ratio is then 1.0, and nothing is written
    back, so voxel_z_um stays unknown for the stages that do need it.
    """
    try:
        _, _, ratio = resolve_voxel_sampling(params, image_metadata)
        return ratio
    except ValueError:
        raw = params.get("anisotropy_ratio")
        if raw not in (None, "", "None"):
            try:
                explicit = float(raw)
            except (TypeError, ValueError):
                explicit = 0.0
            if math.isfinite(explicit) and explicit > 0:
                return explicit
        if n_planes == 1:
            return 1.0
        raise


def resolve_track_z_scale(
    params: dict[str, Any],
    image_metadata: ImageMetadata | None = None,
    *,
    n_planes: int | None = None,
) -> float:
    """Return the tracking ``z_scale`` (= anisotropy ratio z/xy).

    Uses the SAME precedence as segmentation (``resolve_anisotropy_ratio`` /
    ``resolve_voxel_sampling``) — voxel-derived first — so the two stages never
    apply a different Z anisotropy for the same params. Only when voxel sampling
    is undefined does it fall back to an explicit, finite, positive
    ``anisotropy_ratio`` (a deliberate value, e.g. ``1.0`` for isotropic, when a
    ratio is the only calibration available). Never a silent ``1.0`` default: if
    neither voxels nor a usable explicit ratio exist, it raises, except on a
    single plane (``n_planes=1``; see :func:`resolve_anisotropy_ratio`).
    """
    try:
        return resolve_anisotropy_ratio(params, image_metadata, n_planes=n_planes)
    except ValueError:
        raw = params.get("anisotropy_ratio")
        if raw not in (None, "", "None"):
            try:
                explicit = float(raw)
            except (TypeError, ValueError):
                explicit = 0.0
            if math.isfinite(explicit) and explicit > 0:
                return explicit
        raise


# -- Provenance: a user override versus a value copied from the image data ----
#
# ``voxel_xy_um`` / ``voxel_z_um`` are project-wide and win over every file's own
# metadata, so a stored number cannot say whether somebody typed it or a file
# supplied it. Each writer used to guess -- Save & Mark Complete overwrote, the
# page render filled only when blank -- so a corrected Z spacing was reverted on
# Save while a stale one outlived the file it came from (#792).
#
# ``<key>_from_file`` records the value last copied from image data for that
# axis (``FILE_REPORTED_NO_VALUE`` when the data reported none). A stored value
# that differs from the record is an override; this needs no flag column, so a value
# hand-edited in Excel is recognised too. A blank record is a project saved
# before provenance existed.

VOXEL_METADATA_KEYS: tuple[tuple[str, str], ...] = (
    ("voxel_xy_um", "voxel_size_x_um"),
    ("voxel_z_um", "voxel_size_z_um"),
)
VOXEL_FILE_RECORD_SUFFIX = "_from_file"
FILE_REPORTED_NO_VALUE = "unknown"


def _param_text(params: dict[str, Any], key: str) -> str:
    value = params.get(key)
    return "" if value is None else str(value).strip()


def voxel_follows_file(params: dict[str, Any], param_key: str, *, legacy_follows: bool = False) -> bool:
    """Return True when ``param_key`` holds no user override and may track the data.

    Blank always follows. A value equal to its ``_from_file`` record follows --
    compared as numbers, so Excel rewriting ``0.1450`` as ``0.145`` is not an
    edit. With no record (a legacy project) the answer is ``legacy_follows``, so
    each call site keeps its old behaviour until the first write records one.
    """
    current = _param_text(params, param_key)
    if not current:
        return True
    recorded = _param_text(params, param_key + VOXEL_FILE_RECORD_SUFFIX)
    if not recorded:
        return legacy_follows
    current_value = _coerce_positive_float(current)
    recorded_value = _coerce_positive_float(recorded)
    if current_value is None or recorded_value is None:
        return current == recorded
    return math.isclose(current_value, recorded_value, rel_tol=1e-9)


def voxel_file_updates(
    meta: dict[str, Any] | None,
    params: dict[str, Any],
    *,
    clear_unknown: bool,
    legacy_follows: bool = False,
) -> dict[str, str]:
    """Return the voxel params (and their records) that ``meta`` should change.

    For each axis ``meta`` speaks to (its key is present), a value that is not an
    override follows the file and the record moves with it. An override is left
    alone and so is its record: moving the record to a file that happened to
    report the override's value would make it read as file-derived, and the
    next file would replace it. A file that reports no value (``None``) only
    acts when ``clear_unknown``: a following value is cleared and recorded as
    ``FILE_REPORTED_NO_VALUE``. Pass ``clear_unknown=False`` where a row without the value is
    not evidence against it -- a 2-D row inspected in a multi-file project must
    not wipe the Z spacing its 3-D files need.

    ``anisotropy_ratio`` is derived and not handled here; recompute it from the
    resolved voxels after applying these updates.
    """
    updates: dict[str, str] = {}
    if not meta:
        return updates
    for param_key, meta_key in VOXEL_METADATA_KEYS:
        if meta_key not in meta:
            continue
        record_key = param_key + VOXEL_FILE_RECORD_SUFFIX
        if not voxel_follows_file(params, param_key, legacy_follows=legacy_follows):
            # An override keeps its record (see above). A legacy value this site
            # may not replace stays unrecorded: recording the file's value beside
            # it would turn a possibly-stale number into a permanent override.
            continue
        if _coerce_positive_float(meta.get(meta_key)) is None:
            if clear_unknown:
                updates[record_key] = FILE_REPORTED_NO_VALUE
                updates[param_key] = ""
        else:
            updates[record_key] = updates[param_key] = str(meta[meta_key])
    return {k: v for k, v in updates.items() if _param_text(params, k) != v}
