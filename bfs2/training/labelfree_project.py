"""
Autodiscover label-free training pairs from BFS project folders.

Given a BFS project (its ``configs/processing_parameters.csv`` plus the
``preprocessed/`` outputs), this locates the transmitted-light/brightfield INPUT
volume (``bf_channel_index``) and the fluorescence TARGET volume (``nuclei`` or
``cyto`` channel) for each scene, so a label-free fine-tune only needs the project
path — no manual suffix wiring.

The brightfield input is always read from the raw-extraction folder (transmitted
light is not black-ref / z-attenuation / denoise corrected, so it only exists
there). ``fl_source`` selects which version of the *target* fluorescence channel to
learn against:

- ``"raw"`` — the raw-extracted fluorescence (``preprocessed/Raw[_Crop]``).
- ``"preprocessed"`` — the most-corrected fluorescence folder available
  (black-ref + z-attenuation + denoise), letting you train a model that has the
  preprocessing baked into its targets.
- an explicit folder name (e.g. ``"BROffsetCorrected_AttenuationCorrected_Crop"``).

Training a raw-target model and a preprocessed-target model and comparing them is
how you show whether fluorescence z-attenuation is a property of the training data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bfs2.config.params_io import load_params_csv
from bfs2.training.labelfree_trainer import LFSourcePair
from bfs2.utils.folder_naming import parse_folder_name
from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)

_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")


@dataclass
class SegEvalConfig:
    """Segmentation settings read off a project, for the label-free seg eval.

    The label-free model's predicted fluorescence is segmented with the *same* Cellpose
    model + settings the project used on the real fluorescence, so accuracy is measured on
    equal footing. ``nuclei_model``/``cell_model`` are None when the project has no custom
    weights set (the caller then falls back to a built-in model or skips the eval).
    """

    nuclei_model: Path | None
    cell_model: Path | None
    voxel_z_um: float
    anisotropy: float
    nuclei_min_size: int
    cell_min_size: int
    # Channel index of the nuclei fluorescence, for compositing the cell eval the way the gold
    # cell masks were made (cyto + nuclei), not from the single predicted cyto channel.
    nuclei_channel_index: int = 1
    # The rest of the segment stage's Cellpose recipe. The gold masks were produced at
    # ``seg_downsample`` with these thresholds, so segmenting the prediction at full
    # resolution with Cellpose's defaults measured it against a DIFFERENT Cellpose pass
    # (and took ~10 min/scene -- benchmark variant A -- instead of ~1).
    downsample: int = 1
    use_bfloat16: bool = False
    use_tensorrt: bool = True
    tensorrt_exact: bool = False
    # Extra ``eval_3d_flows`` kwargs per compartment (thresholds, flow smoothing, niter,
    # normalize, batch_size), composed exactly as ``run_segmentation_pipeline`` does.
    nuclei_cellpose_kwargs: dict[str, Any] = field(default_factory=dict)
    cell_cellpose_kwargs: dict[str, Any] = field(default_factory=dict)
    # Lateral voxel size, for the physical-unit shape metrics (surface distance, ellipsoid fit).
    voxel_xy_um: float = 0.15


def _wslify(raw: str) -> str:
    """Best-effort Windows-drive -> WSL-mount rewrite (``C:\\dev\\x`` -> ``/mnt/c/dev/x``)."""
    match = _WIN_DRIVE_RE.match(raw.strip())
    if match:
        drive, rest = match.group(1).lower(), match.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return raw.replace("\\", "/")


def _resolve_existing_model(raw: str) -> Path | None:
    """Resolve a configured model path, trying a WSL-mount rewrite; None if not found.

    A weights URL resolves to its verified local copy, downloaded on first use.
    """
    raw = (raw or "").strip()
    if not raw:
        return None
    from bfs2.segmentation.model_urls import fetch_model_url, is_model_url

    if is_model_url(raw):
        return fetch_model_url(raw)
    direct = Path(raw)
    if direct.exists():
        return direct
    alt = Path(_wslify(raw))
    return alt if alt.exists() else None


def discover_seg_eval_config(project_dir: Path, compartment: str | None = None) -> SegEvalConfig:
    """Read the project's Cellpose model paths, voxel size and anisotropy for seg eval.

    ``compartment`` (``"nuclei"`` or ``"cell"``) resolves only that compartment's model, so the
    other's setting is never downloaded and cannot fail the eval; None resolves both.

    Pulls ``seg_model_nuc``/``seg_model_cyto`` (custom weights), ``voxel_z_um`` (z-centroid
    micrometers), the effective anisotropy (``seg_anisotropy_override_value`` when override
    is on, else ``anisotropy_ratio``), and per-compartment ``min_size`` from the project's
    ``processing_parameters.csv``. Windows model paths are rewritten to WSL mounts when the
    original does not resolve.
    """
    params = load_params_csv(find_param_csv(project_dir))

    def _num(key: str, default: float) -> float:
        raw = str(params.get(key, "")).strip()
        try:
            return float(raw) if raw else default
        except ValueError:
            return default

    def _flag(key: str, default: bool = False) -> bool:
        raw = str(params.get(key, "")).strip().lower()
        return raw in {"true", "1", "yes", "on"} if raw else default

    anisotropy = (
        _num("seg_anisotropy_override_value", 1.0)
        if _flag("seg_anisotropy_override")
        else _num("anisotropy_ratio", 1.0)
    )

    return SegEvalConfig(
        nuclei_model=_resolve_existing_model(params.get("seg_model_nuc", "")) if compartment != "cell" else None,
        cell_model=_resolve_existing_model(params.get("seg_model_cyto", "")) if compartment != "nuclei" else None,
        voxel_z_um=_num("voxel_z_um", 1.0),
        anisotropy=anisotropy,
        nuclei_min_size=int(_num("seg_nuclei_min_size", 1000)),
        cell_min_size=int(_num("seg_cell_min_size", 2000)),
        nuclei_channel_index=int(_num("nuclei_channel_index", 1)),
        downsample=max(1, int(_num("seg_downsample", 2))),
        use_bfloat16=_flag("seg_use_bfloat16"),
        use_tensorrt=_flag("seg_use_tensorrt", True),  # the segment stage's default
        tensorrt_exact=_flag("seg_tensorrt_exact"),
        nuclei_cellpose_kwargs=cellpose_eval_kwargs(params, "nuclei"),
        cell_cellpose_kwargs=cellpose_eval_kwargs(params, "cell"),
        voxel_xy_um=_num("voxel_xy_um", 0.15),
    )


def cellpose_eval_kwargs(params: dict[str, Any], compartment: str) -> dict[str, Any]:
    """``eval_3d_flows`` kwargs for one compartment, composed as the segment stage composes them.

    Same keys and defaults as ``run_segmentation_pipeline`` (``seg_<c>_flow_threshold``,
    ``seg_<c>_cellprob_threshold``, ``seg_<c>_flow3d_smooth_z``/``_xy``, ``seg_<c>_normalize``,
    ``seg_<c>_niter``, ``seg_batch_size``), including its flow-smoothing rule: both sigmas zero
    -> no smoothing, equal -> one isotropic sigma, otherwise a ``[z, y, x]`` list.
    """
    c = "cell" if compartment == "cell" else "nuclei"

    def _get(key: str, default: str) -> str:
        raw = str(params.get(key, "")).strip()
        return raw if raw else default

    smooth_z = float(_get(f"seg_{c}_flow3d_smooth_z", "3.0"))
    smooth_xy = float(_get(f"seg_{c}_flow3d_smooth_xy", "0.0"))
    flow3d_smooth: float | list[float]
    if smooth_z == 0 and smooth_xy == 0:
        flow3d_smooth = 0
    elif smooth_z == smooth_xy:
        flow3d_smooth = smooth_z
    else:
        flow3d_smooth = [smooth_z, smooth_xy, smooth_xy]
    return {
        "flow_threshold": float(_get(f"seg_{c}_flow_threshold", "0.0")),
        "cellprob_threshold": float(_get(f"seg_{c}_cellprob_threshold", "0.0")),
        "flow3D_smooth": flow3d_smooth,
        "normalize": _get(f"seg_{c}_normalize", "True").lower() == "true",
        "niter": int(float(_get(f"seg_{c}_niter", "0"))),
        "batch_size": int(float(_get("seg_batch_size", "32"))),
    }


#: compartment -> the processing_parameters.csv key giving its fluorescence channel index.
_COMPARTMENT_CHANNEL_PARAM = {"nuclei": "nuclei_channel_index", "cell": "cyto_channel_index"}
_BRIGHTFIELD_PARAM = "bf_channel_index"

_SCENE_TP_RE = re.compile(r"_S(\d+)_C\d+_T(\d+)", re.IGNORECASE)


def find_param_csv(project_dir: Path) -> Path:
    """Locate a project's processing_parameters.csv.

    Raises:
        FileNotFoundError: If no parameter CSV is found.
    """
    candidates = [
        project_dir / "configs" / "processing_parameters.csv",
        project_dir / "processing_parameters.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    found = (
        sorted((project_dir / "configs").glob("processing_parameters*.csv"))
        if (project_dir / "configs").is_dir()
        else []
    )
    if found:
        return found[0]
    raise FileNotFoundError(
        f"No processing_parameters.csv under {project_dir} (looked in ./ and ./configs). "
        f"Label-free training autodiscovery needs the project's parameter CSV for channel indices."
    )


def _channel_index(params: dict[str, str], key: str, what: str) -> int:
    """Read an integer channel index from params, with an actionable error."""
    raw = (params.get(key) or "").strip()
    if raw == "":
        raise ValueError(
            f"{key} is not set in the project's processing_parameters.csv; cannot locate the {what} channel."
        )
    return int(raw)


def _correction_score(folder_name: str) -> int:
    """Rank a preprocessed folder by how many corrections it applies (higher = deeper)."""
    p = parse_folder_name(folder_name)
    score = 0
    if p["blackref_mode"] != "none":
        score += 1
    if p["z_attenuation"]:
        score += 2
    if p["denoise"]:
        score += 4
    return score


def _is_raw_folder(folder_name: str) -> bool:
    """True for a raw-extraction folder (no black-ref / z-atten / denoise).

    The label-free stage's own output folder (``LabelFree``, ``LabelFree_Crop``) carries none of those corrections
    either, but it holds predicted fluorescence, never the brightfield a model trains on.
    """
    if folder_name.startswith("LabelFree"):
        return False
    p = parse_folder_name(folder_name)
    return p["blackref_mode"] == "none" and not p["z_attenuation"] and not p["denoise"]


def _preproc_dirs(project_dir: Path) -> list[Path]:
    """All scene-bearing folders under ``preprocessed/`` (each holds ``*_S*`` scene dirs)."""
    root = project_dir / "preprocessed"
    if not root.is_dir():
        raise FileNotFoundError(f"No preprocessed/ folder under {project_dir}.")
    return sorted(d for d in root.iterdir() if d.is_dir() and any(d.glob("*_S*")))


def select_input_folder(project_dir: Path) -> Path:
    """Return the raw-extraction folder holding the brightfield channel.

    Prefers a cropped raw folder when present (matches the rest of the project).

    Raises:
        FileNotFoundError: If no raw folder exists.
    """
    raws = [d for d in _preproc_dirs(project_dir) if _is_raw_folder(d.name)]
    if not raws:
        raise FileNotFoundError(
            f"No raw-extraction folder under {project_dir}/preprocessed (need the brightfield source)."
        )
    # Prefer a cropped raw folder (e.g. Raw_Crop) to align with corrected outputs.
    cropped = [d for d in raws if parse_folder_name(d.name)["crop"]]
    return (cropped or raws)[0]


def _gate_alignment_provenance(target_folder: Path, use_aligned: str) -> None:
    """Assert the resolved fluorescence TARGET folder's bead-alignment provenance for ``use_aligned``.

    ``"auto"`` accepts either state and only logs it; ``"aligned"``/``"unaligned"`` require the
    target folder to carry (or lack) the dir-level alignment marker, failing loud otherwise so an
    aligned-vs-unaligned A/B run cannot silently train on the wrong target.

    Raises:
        ValueError: If ``use_aligned`` is not one of ``"auto"``, ``"aligned"``, ``"unaligned"``,
            or if the target's alignment state does not match an explicit request.
    """
    if use_aligned not in ("auto", "aligned", "unaligned"):
        raise ValueError(f"use_aligned must be 'auto', 'aligned', or 'unaligned', got {use_aligned!r}.")
    from bfs2.preprocessing.channel_alignment import is_aligned_folder

    aligned = is_aligned_folder(target_folder)
    if use_aligned == "aligned" and not aligned:
        raise ValueError(
            f"use_aligned='aligned' but target folder {target_folder} has no bead-alignment provenance "
            f"(no alignment.json marker / .aligned sentinels). Run the 'align' preprocessing stage first, "
            f"or train with use_aligned='auto'/'unaligned'."
        )
    if use_aligned == "unaligned" and aligned:
        raise ValueError(
            f"use_aligned='unaligned' but target folder {target_folder} is bead-aligned (carries alignment "
            f"provenance). Point fl_source at an unaligned folder, or train with use_aligned='auto'/'aligned'."
        )
    logger.info("Target folder %s alignment=%s (use_aligned=%s).", target_folder.name, aligned, use_aligned)


def select_target_folder(project_dir: Path, fl_source: str, use_aligned: str = "auto") -> Path:
    """Return the folder to read the fluorescence TARGET from for ``fl_source``.

    ``use_aligned`` gates the resolved folder's bead-alignment provenance: ``"auto"`` accepts and
    logs whatever the folder is, while ``"aligned"``/``"unaligned"`` assert it IS / IS NOT
    bead-aligned before training (see :func:`_gate_alignment_provenance`).

    Raises:
        ValueError: If ``fl_source`` is an explicit name that is not present, or the folder's
            alignment state does not match an explicit ``use_aligned``.
        FileNotFoundError: If no suitable folder exists.
    """
    dirs = _preproc_dirs(project_dir)
    if fl_source == "raw":
        target = select_input_folder(project_dir)
    elif fl_source == "preprocessed":
        corrected = [(d, _correction_score(d.name)) for d in dirs]
        corrected = [(d, s) for d, s in corrected if s > 0]
        if not corrected:
            raise FileNotFoundError(
                f"fl_source='preprocessed' but no corrected folder found under {project_dir}/preprocessed."
            )
        corrected.sort(key=lambda ds: ds[1], reverse=True)
        target = corrected[0][0]
    else:
        # Explicit folder name.
        match = [d for d in dirs if d.name == fl_source]
        if not match:
            available = ", ".join(d.name for d in dirs)
            raise ValueError(
                f"fl_source folder {fl_source!r} not found under {project_dir}/preprocessed. Available: {available}."
            )
        target = match[0]
    _gate_alignment_provenance(target, use_aligned)
    return target


def _index_scene_files(folder: Path, channel: int) -> dict[tuple[str, str], Path]:
    """Map (scene_dir_name, timepoint) -> file for the given channel within a folder."""
    out: dict[tuple[str, str], Path] = {}
    for scene_dir in sorted(d for d in folder.iterdir() if d.is_dir()):
        for f in scene_dir.glob(f"*_C{channel}_T*.tif"):
            m = _SCENE_TP_RE.search(f.name)
            if m:
                out[(scene_dir.name, m.group(2))] = f
    return out


def discover_project_pairs(
    project_dir: Path, compartment: str, fl_source: str, use_aligned: str = "auto"
) -> list[LFSourcePair]:
    """Discover (brightfield input, fluorescence target) pairs for one project.

    ``use_aligned`` gates the fluorescence target folder's bead-alignment provenance (see
    :func:`select_target_folder`).

    Raises:
        ValueError: If ``compartment`` is unknown or channel indices are missing.
        FileNotFoundError: If required folders are absent.
    """
    if compartment not in _COMPARTMENT_CHANNEL_PARAM:
        raise ValueError(f"compartment must be 'nuclei' or 'cell', got {compartment!r}.")

    params = load_params_csv(find_param_csv(project_dir))
    bf_idx = _channel_index(params, _BRIGHTFIELD_PARAM, "brightfield/transmitted-light")
    fl_idx = _channel_index(params, _COMPARTMENT_CHANNEL_PARAM[compartment], f"{compartment} fluorescence")

    input_folder = select_input_folder(project_dir)
    target_folder = select_target_folder(project_dir, fl_source, use_aligned)

    inputs = _index_scene_files(input_folder, bf_idx)
    targets = _index_scene_files(target_folder, fl_idx)

    pairs: list[LFSourcePair] = []
    for key in sorted(inputs.keys() & targets.keys()):
        scene_name, tp = key
        pairs.append(
            LFSourcePair(
                stem=f"{scene_name}_T{tp}",
                input_path=inputs[key],
                target_path=targets[key],
                dataset_dir=project_dir,
            )
        )

    missing = len(inputs) - len(pairs)
    logger.info(
        "Project %s: %d (input C%d @ %s, target C%d @ %s) pairs%s.",
        project_dir.name,
        len(pairs),
        bf_idx,
        input_folder.name,
        fl_idx,
        target_folder.name,
        f" ({missing} brightfield scene(s) had no matching target)" if missing > 0 else "",
    )
    return pairs


def read_training_csv(csv_path: Path) -> list[Path]:
    """Read a training CSV that lists project folder paths (one per row).

    Accepts a header column named ``project_path``/``project``/``path`` (case-insensitive),
    or a plain one-path-per-line file. Blank lines and ``#`` comments are ignored.

    Raises:
        ValueError: If no project paths are found.
    """
    import csv as _csv

    rows = [r for r in csv_path.read_text().splitlines() if r.strip() and not r.lstrip().startswith("#")]
    if not rows:
        raise ValueError(f"Training CSV {csv_path} is empty.")
    paths: list[Path] = []
    header = [h.strip().lower() for h in next(_csv.reader([rows[0]]))]
    col = next((i for i, h in enumerate(header) if h in ("project_path", "project", "path")), None)
    if col is not None:
        for r in rows[1:]:
            fields = next(_csv.reader([r]))
            if col < len(fields) and fields[col].strip():
                paths.append(Path(fields[col].strip()))
    else:
        # No recognized header — treat every non-comment line as a path.
        paths = [Path(next(_csv.reader([r]))[0].strip()) for r in rows if next(_csv.reader([r]))[0].strip()]
    if not paths:
        raise ValueError(f"No project paths found in {csv_path}. Use a 'project_path' column or one path per line.")
    return paths


def discover_pairs(
    project_dirs: list[Path],
    training_csv: Path | None,
    compartment: str,
    fl_source: str,
    use_aligned: str = "auto",
) -> list[LFSourcePair]:
    """Pool (input, target) pairs across project dirs and/or a training CSV of project paths.

    ``use_aligned`` gates each project's fluorescence target folder alignment provenance (see
    :func:`select_target_folder`).
    """
    projects: list[Path] = list(project_dirs)
    if training_csv is not None:
        projects.extend(read_training_csv(Path(training_csv)))
    if not projects:
        raise ValueError("No projects given; pass project_dirs and/or training_csv.")

    pairs: list[LFSourcePair] = []
    for proj in projects:
        proj = Path(proj)
        if not proj.is_dir():
            logger.warning("Skipping project (not a directory): %s", proj)
            continue
        pairs.extend(discover_project_pairs(proj, compartment, fl_source, use_aligned))
    logger.info("Discovered %d label-free pair(s) across %d project(s).", len(pairs), len(projects))
    return pairs
