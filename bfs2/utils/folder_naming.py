"""
Folder naming conventions for BFS2 processing pipeline.

This module provides utilities for generating folder names that encode
the processing chain, following the pattern:

Preprocessing:
    - Raw: raw extracted (no correction)
    - FixedOffsetCorrected: fixed pixel offset correction
    - BROffsetCorrected: black reference image subtraction

    With optional suffixes:
    - _AttenuationCorrected: if z_attenuation is enabled
    - _Denoised: if denoising is enabled
    - _Crop: if cropping is enabled

Segmentation:
    - {preproc_name}_{seg_method}: e.g., FixedOffsetCorrected_2d_stitched

Tracking:
    - {preproc_name}_{seg_method}_tracked

Examples:
    - Raw_Denoised_2d_stitched
    - FixedOffsetCorrected_AttenuationCorrected_3d_flow
    - FixedOffsetCorrected_2d_stitched_tracked
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# Preprocessing folder mappings
PREPROC_BASE_FOLDERS = {
    "offset": "FixedOffsetCorrected",
    "image": "BROffsetCorrected",
    "none": "Raw",
}

PREPROC_DISPLAY_NAMES = {
    "Raw": "Raw (no preprocessing)",
    "Raw_Denoised": "Raw Denoised",
    "Raw_AttenuationCorrected": "Raw + Attenuation Corrected",
    "Raw_AttenuationCorrected_Denoised": "Raw + Attenuation + Denoised",
    "FixedOffsetCorrected": "Fixed Offset Corrected",
    "FixedOffsetCorrected_Denoised": "Fixed Offset Corrected Denoised",
    "FixedOffsetCorrected_AttenuationCorrected": "Fixed Offset + Attenuation Corrected",
    "FixedOffsetCorrected_AttenuationCorrected_Denoised": "Fixed Offset + Attenuation + Denoised",
    "BROffsetCorrected": "Black Ref Subtracted",
    "BROffsetCorrected_Denoised": "Black Ref Subtracted Denoised",
    "BROffsetCorrected_AttenuationCorrected": "Black Ref + Attenuation Corrected",
    "BROffsetCorrected_AttenuationCorrected_Denoised": "Black Ref + Attenuation + Denoised",
    "LabelFree": "Label-Free",
    "LabelFree_Crop": "Label-Free (Cropped)",
}

# Input-source selectbox value -> preprocessing folder. "Label Free" is the legacy CSV spelling.
PREPROC_SOURCE_FOLDERS = {display: folder for folder, display in PREPROC_DISPLAY_NAMES.items()}
PREPROC_SOURCE_FOLDERS["Label Free"] = "LabelFree"

# Segmentation methods
SEG_METHODS = ["2d_stitched", "3d_flow"]


_MAIN_FEATURES_RE = re.compile(r"^(?:.+_)?features(?:_\d{8}_\d{6})?$")


def is_main_features_table(path: str | Path) -> bool:
    """True for the main per-object features table, ``[<source>_]features[_<YYYYMMDD_HHMMSS>].<ext>``.

    The features step writes several tables beside it after it: per-compartment
    sidecars, per-scene splits, ``*_structure_<engine>_C<ch>.csv`` and
    ``*_nellie_<level>.csv``. A "newest file in features/" fallback must not pick those.
    """
    stem = Path(path).stem
    return bool(_MAIN_FEATURES_RE.match(stem)) and not stem.startswith("cp_features")


def prefer_main_features_tables(paths: list[Path]) -> list[Path]:
    """The main features tables among ``paths`` when there are any, else ``paths`` unchanged."""
    main = [p for p in paths if is_main_features_table(p)]
    return main or list(paths)


def get_preproc_folder_name(
    blackref_mode: str = "offset",
    z_attenuation: bool = False,
    denoise: bool = False,
    crop: bool = False,
) -> str:
    """
    Build preprocessing output folder name based on enabled corrections.

    Args:
        blackref_mode: Black reference mode ("offset", "image", or "none")
        z_attenuation: Whether z-attenuation correction is enabled
        denoise: Whether denoising is enabled
        crop: Whether cropping is enabled

    Returns:
        Folder name encoding the preprocessing chain

    Examples:
        >>> get_preproc_folder_name("offset")
        'FixedOffsetCorrected'
        >>> get_preproc_folder_name("offset", z_attenuation=True, denoise=True)
        'FixedOffsetCorrected_AttenuationCorrected_Denoised'
        >>> get_preproc_folder_name("none", denoise=True, crop=True)
        'Raw_Denoised_Crop'
    """
    # Base folder from black reference mode
    base = PREPROC_BASE_FOLDERS.get(blackref_mode, "FixedOffsetCorrected")

    parts = [base]

    # Add correction suffixes in order
    if z_attenuation:
        parts.append("AttenuationCorrected")
    if denoise:
        parts.append("Denoised")
    if crop:
        parts.append("Crop")

    return "_".join(parts)


def get_preproc_folder_from_params(params: dict[str, Any]) -> str:
    """
    Build preprocessing folder name from parameters dictionary.

    Args:
        params: Parameters dictionary with keys like 'blackref_mode',
                'z_attenuation', 'denoise', 'crop_enabled'

    Returns:
        Folder name encoding the preprocessing chain
    """

    def get_param(key: str, default: Any = None) -> Any:
        val = params.get(key, default)
        if isinstance(val, str):
            if val.lower() in ("true", "1", "yes"):
                return True
            if val.lower() in ("false", "0", "no", ""):
                return False
        return val

    return get_preproc_folder_name(
        blackref_mode=get_param("blackref_mode", "offset"),
        z_attenuation=get_param("z_attenuation", False),
        denoise=get_param("denoise", False),
        crop=get_param("crop_enabled", False),
    )


def get_seg_folder_name(
    preproc_folder: str,
    seg_method: str,
) -> str:
    """
    Build segmentation output folder name.

    Args:
        preproc_folder: Preprocessing folder name (e.g., "FixedOffsetCorrected")
        seg_method: Segmentation method ("2d_stitched" or "3d_flow")

    Returns:
        Folder name encoding preprocessing + segmentation

    Examples:
        >>> get_seg_folder_name("FixedOffsetCorrected", "3d_flow")
        'FixedOffsetCorrected_3d_flow'
    """
    return f"{preproc_folder}_{seg_method}"


def get_seg_folder_from_params(params: dict[str, Any]) -> str:
    """
    Build segmentation folder name from parameters dictionary.

    Args:
        params: Parameters dictionary with preprocessing and segmentation params

    Returns:
        Folder name encoding preprocessing + segmentation chain
    """
    preproc_folder = get_preproc_folder_from_params(params)

    # Get segmentation method
    seg_method = params.get("seg_method", "2d_stitched")
    if isinstance(seg_method, str):
        # Normalize method name
        seg_method = seg_method.lower().replace("-", "_")
        if "3d" in seg_method or "flow" in seg_method:
            seg_method = "3d_flow"
        else:
            seg_method = "2d_stitched"

    return get_seg_folder_name(preproc_folder, seg_method)


def get_track_folder_name(seg_folder: str) -> str:
    """
    Build tracking output folder name.

    Args:
        seg_folder: Segmentation folder name

    Returns:
        Folder name with _tracked suffix

    Examples:
        >>> get_track_folder_name("FixedOffsetCorrected_2d_stitched")
        'FixedOffsetCorrected_2d_stitched_tracked'
    """
    return f"{seg_folder}_tracked"


def get_track_folder_from_params(params: dict[str, Any]) -> str:
    """
    Build tracking folder name from parameters dictionary.

    Args:
        params: Parameters dictionary

    Returns:
        Folder name encoding full processing chain + tracked
    """
    seg_folder = get_seg_folder_from_params(params)
    return get_track_folder_name(seg_folder)


def get_display_name(folder_name: str) -> str:
    """
    Get human-readable display name for a folder.

    Args:
        folder_name: Folder name (e.g., "FixedOffsetCorrected_3d_flow")

    Returns:
        Human-readable display name
    """
    # Check for exact match first
    if folder_name in PREPROC_DISPLAY_NAMES:
        return PREPROC_DISPLAY_NAMES[folder_name]

    # Add cropped versions
    for base, display in PREPROC_DISPLAY_NAMES.items():
        if folder_name == f"{base}_Crop":
            return f"{display} (Cropped)"

    # Check for segmentation folder
    for preproc, preproc_display in PREPROC_DISPLAY_NAMES.items():
        for seg_method in SEG_METHODS:
            if folder_name == f"{preproc}_{seg_method}":
                return f"{preproc_display} -> {seg_method}"
            if folder_name == f"{preproc}_{seg_method}_tracked":
                return f"{preproc_display} -> {seg_method} (tracked)"
            # Cropped versions
            if folder_name == f"{preproc}_Crop_{seg_method}":
                return f"{preproc_display} (Cropped) -> {seg_method}"
            if folder_name == f"{preproc}_Crop_{seg_method}_tracked":
                return f"{preproc_display} (Cropped) -> {seg_method} (tracked)"

    # Fallback: return as-is
    return folder_name


def scan_preproc_directories(project_root: Path) -> list[tuple[str, str]]:
    """
    Scan project_root for existing preprocessing output directories.

    Args:
        project_root: Project root directory path

    Returns:
        List of (display_name, directory_name) tuples for existing directories
    """
    preproc_dirs: list[tuple[str, str]] = []

    if not project_root.exists():
        return preproc_dirs

    # Build all possible preprocessing folder names
    all_preproc_names = list(PREPROC_DISPLAY_NAMES.keys())
    # Add cropped versions only for base names that don't already end with _Crop
    all_preproc_names.extend([f"{name}_Crop" for name in PREPROC_DISPLAY_NAMES.keys() if not name.endswith("_Crop")])
    all_preproc_names = list(dict.fromkeys(all_preproc_names))

    for folder_name in all_preproc_names:
        dir_path = project_root / folder_name

        if dir_path.exists() and dir_path.is_dir():
            # Check if it has actual content (TIFF files)
            has_content = any(dir_path.rglob("*.tif")) or any(dir_path.rglob("*.tiff"))
            if has_content:
                display_name = get_display_name(folder_name)
                preproc_dirs.append((display_name, folder_name))

    # Sort by display name
    preproc_dirs.sort(key=lambda x: x[0])

    return preproc_dirs


def scan_seg_directories(project_root: Path) -> list[tuple[str, str]]:
    """
    Scan project_root for existing segmentation output directories.

    Args:
        project_root: Project root directory path

    Returns:
        List of (display_name, directory_name) tuples for existing directories
    """
    seg_dirs: list[tuple[str, str]] = []

    if not project_root.exists():
        return seg_dirs

    # Build all possible preprocessing folder names
    all_preproc_names = list(PREPROC_DISPLAY_NAMES.keys())
    # Add cropped versions only for base names that don't already end with _Crop
    all_preproc_names.extend([f"{name}_Crop" for name in PREPROC_DISPLAY_NAMES.keys() if not name.endswith("_Crop")])
    all_preproc_names = list(dict.fromkeys(all_preproc_names))

    for preproc_name in all_preproc_names:
        for seg_method in SEG_METHODS:
            dir_name = f"{preproc_name}_{seg_method}"
            dir_path = project_root / dir_name

            if dir_path.exists() and dir_path.is_dir():
                display_name = get_display_name(dir_name)
                seg_dirs.append((display_name, dir_name))

            # Also check for tracked versions
            tracked_dir_name = f"{dir_name}_tracked"
            tracked_dir_path = project_root / tracked_dir_name

            if tracked_dir_path.exists() and tracked_dir_path.is_dir():
                display_name = get_display_name(tracked_dir_name)
                seg_dirs.append((display_name, tracked_dir_name))

    # Sort by display name
    seg_dirs.sort(key=lambda x: x[0])

    return seg_dirs


def parse_folder_name(folder_name: str) -> dict[str, Any]:
    """
    Parse a folder name to extract processing chain information.

    Args:
        folder_name: Folder name to parse

    Returns:
        Dictionary with parsed components:
        - blackref_mode: "offset", "image", or "none"
        - z_attenuation: bool
        - denoise: bool
        - crop: bool
        - seg_method: str or None
        - tracked: bool
    """
    result: dict[str, Any] = {
        "blackref_mode": "none",
        "z_attenuation": False,
        "denoise": False,
        "crop": False,
        "seg_method": None,
        "tracked": False,
    }

    name = folder_name

    # Check for tracked suffix
    if name.endswith("_tracked"):
        result["tracked"] = True
        name = name[:-8]  # Remove "_tracked"

    # Check for segmentation method
    for method in SEG_METHODS:
        if name.endswith(f"_{method}"):
            result["seg_method"] = method
            name = name[: -(len(method) + 1)]  # Remove "_method"
            break

    # Parse preprocessing parts
    if name.startswith("FixedOffsetCorrected"):
        result["blackref_mode"] = "offset"
        name = name[len("FixedOffsetCorrected") :]
    elif name.startswith("BROffsetCorrected"):
        result["blackref_mode"] = "image"
        name = name[len("BROffsetCorrected") :]
    elif name.startswith("Raw"):
        result["blackref_mode"] = "none"
        name = name[len("Raw") :]

    # Parse suffixes
    if "_AttenuationCorrected" in name:
        result["z_attenuation"] = True
    if "_Denoised" in name:
        result["denoise"] = True
    if "_Crop" in name:
        result["crop"] = True

    return result


# =============================================================================
# Unified Path Resolution for Preprocessing Steps
# =============================================================================

# Centralized input source mappings - used by both UI and orchestrator
_SCENE_SUBDIR_RE = re.compile(r"_S\d+$")

INPUT_SOURCE_TO_FOLDER = {
    "raw": "Raw",
    "fixedoffset_corrected": "FixedOffsetCorrected",
    "br_corrected": "BROffsetCorrected",
    "fixedoffset_attenuationcorrected": "FixedOffsetCorrected_AttenuationCorrected",
    "br_attenuationcorrected": "BROffsetCorrected_AttenuationCorrected",
    "raw_attenuationcorrected": "Raw_AttenuationCorrected",
}

# Valid input sources for each step (order determines auto-detection priority)
STEP_INPUT_SOURCES = {
    "black_reference": ["raw"],  # BR always reads from Raw
    "z_attenuation": ["auto", "raw", "fixedoffset_corrected", "br_corrected"],
    "denoise": [
        "auto",
        "raw",
        "fixedoffset_corrected",
        "br_corrected",
        "fixedoffset_attenuationcorrected",
        "br_attenuationcorrected",
        "raw_attenuationcorrected",
        "custom",
    ],
}

# Auto-detection priority for each step (most processed first)
AUTO_DETECTION_PRIORITY = {
    "z_attenuation": [
        "fixedoffset_corrected",
        "br_corrected",
        "raw",
    ],
    "denoise": [
        "fixedoffset_attenuationcorrected",
        "br_attenuationcorrected",
        "raw_attenuationcorrected",
        "fixedoffset_corrected",
        "br_corrected",
        "raw",
    ],
}


def is_label_free_source(value: object) -> bool:
    """Return True when ``value`` names the Label-Free input source (Issue #245).

    Normalizes by lowercasing and stripping all non-alphanumeric characters,
    then compares against ``"labelfree"``. This matches every reasonable
    spelling variant a persisted CSV or hand-edited params file may carry --
    ``"Label-Free"``, ``"Label Free"``, ``"labelfree"``, ``"Label_Free"``,
    ``"LABEL-FREE"`` -- so the GUI and CLI route Label-Free input through the
    ``lf_*`` channel indices instead of silently falling through to
    fluorescent-channel routing. Brightfield/raw/etc. return False.
    """
    if value is None:
        return False
    normalized = "".join(ch for ch in str(value).lower() if ch.isalnum())
    return normalized == "labelfree"


def get_input_source_display_name(source: str) -> str:
    """Get human-readable display name for an input source option."""
    display_names = {
        "auto": "Auto (use previous stage output)",
        "raw": "Raw",
        "fixedoffset_corrected": "Fixed Offset Corrected",
        "br_corrected": "Black Ref Subtracted",
        "fixedoffset_attenuationcorrected": "Fixed Offset + Attenuation",
        "br_attenuationcorrected": "Black Ref + Attenuation",
        "raw_attenuationcorrected": "Raw + Attenuation",
        "custom": "Custom Path",
    }
    return display_names.get(source, source)


def get_crop_suffix_from_params(params: dict[str, Any]) -> str:
    """Get the crop suffix based on params (avoids circular import with crop.py)."""
    crop_enabled = params.get("crop_enabled", False)
    if isinstance(crop_enabled, str):
        crop_enabled = crop_enabled.lower() in ("true", "1", "yes")
    return "_Crop" if crop_enabled else ""


def resolve_preprocessing_paths(
    project_root: Path,
    params: dict[str, Any],
    step: str,
) -> dict[str, Any]:
    """
    Resolve input and output paths for a preprocessing step.

    Args:
        project_root: Project root directory
        params: Processing parameters dict
        step: One of "black_reference", "z_attenuation", "denoise"

    Returns:
        Dictionary with:
        - input_source: str - The selected input source option
        - input_folder: str - Input folder name (without path)
        - output_folder: str - Output folder name (without path)
        - input_path: Path | None - Full input path (None if not exists)
        - output_path: Path | None - Full output path (None if not exists)
        - input_exists: bool - Whether input directory exists
        - output_exists: bool - Whether output directory exists with content
    """
    preprocessed_dir = project_root / "preprocessed"
    suffix = get_crop_suffix_from_params(params)

    result: dict[str, Any] = {
        "input_source": "auto",
        "input_folder": "",
        "output_folder": "",
        "input_path": None,
        "output_path": None,
        "input_exists": False,
        "output_exists": False,
    }

    if step == "black_reference":
        # Black reference always reads from Raw
        blackref_mode = params.get("blackref_mode", "offset")

        input_folder = f"Raw{suffix}"
        if blackref_mode == "offset":
            output_folder = f"FixedOffsetCorrected{suffix}"
        else:
            output_folder = f"BROffsetCorrected{suffix}"

        result["input_source"] = "raw"
        result["input_folder"] = input_folder
        result["output_folder"] = output_folder

    elif step == "z_attenuation":
        # Z-attenuation can read from Raw, FixedOffsetCorrected, or BROffsetCorrected
        input_source = params.get("zatt_input_source", "auto")
        if input_source not in STEP_INPUT_SOURCES["z_attenuation"]:
            input_source = "auto"

        input_folder = None
        if input_source == "auto":
            # Auto-detect: find most processed available folder
            for source in AUTO_DETECTION_PRIORITY["z_attenuation"]:
                folder = f"{INPUT_SOURCE_TO_FOLDER[source]}{suffix}"
                if (preprocessed_dir / folder).exists():
                    input_folder = folder
                    input_source = source
                    break
            if not input_folder:
                input_folder = f"Raw{suffix}"
                input_source = "raw"
        else:
            input_folder = f"{INPUT_SOURCE_TO_FOLDER[input_source]}{suffix}"

        # Output is input base + AttenuationCorrected
        input_base = input_folder.replace(suffix, "")
        output_folder = f"{input_base}_AttenuationCorrected{suffix}"

        result["input_source"] = input_source
        result["input_folder"] = input_folder
        result["output_folder"] = output_folder

    elif step == "denoise":
        # Denoise can read from any preprocessing stage
        input_source = params.get("denoise_input_source", "auto")
        if input_source not in STEP_INPUT_SOURCES["denoise"]:
            input_source = "auto"

        input_folder = None
        if input_source == "auto":
            # Auto-detect: find most processed available folder
            for source in AUTO_DETECTION_PRIORITY["denoise"]:
                folder = f"{INPUT_SOURCE_TO_FOLDER[source]}{suffix}"
                if (preprocessed_dir / folder).exists():
                    input_folder = folder
                    input_source = source
                    break
            if not input_folder:
                input_folder = f"Raw{suffix}"
                input_source = "raw"
        elif input_source == "custom":
            custom_path = params.get("denoise_input_path", "")
            if custom_path:
                input_folder = Path(custom_path).name
            else:
                input_folder = f"Raw{suffix}"
        else:
            input_folder = f"{INPUT_SOURCE_TO_FOLDER[input_source]}{suffix}"

        # Output is input base + Denoised
        input_base = input_folder.replace(suffix, "")
        output_folder = f"{input_base}_Denoised{suffix}"

        result["input_source"] = input_source
        result["input_folder"] = input_folder
        result["output_folder"] = output_folder

    # Resolve actual paths and check existence
    if result["input_folder"]:
        input_path = preprocessed_dir / result["input_folder"]
        if input_path.exists():
            result["input_path"] = input_path
            result["input_exists"] = True

    if result["output_folder"]:
        output_path = preprocessed_dir / result["output_folder"]
        if output_path.exists():
            # Check if it has actual content - either directly or in scene subdirectories
            has_content = any(output_path.rglob("*.tif")) or any(output_path.rglob("*.tiff"))

            # Also explicitly check scene subdirectories (e.g., *_S0, *_S1)
            # This handles cases where rglob might miss files due to filesystem issues
            if not has_content:
                import re

                for subdir in output_path.iterdir():
                    if subdir.is_dir() and re.search(r"_S\d+$", subdir.name):
                        if any(subdir.glob("*.tif")) or any(subdir.glob("*.tiff")):
                            has_content = True
                            break

            if has_content:
                result["output_path"] = output_path
                result["output_exists"] = True

    return result


def get_step_input_options(step: str) -> list[str]:
    """Get the valid input source options for a preprocessing step."""
    return STEP_INPUT_SOURCES.get(step, [])


def scan_mask_directories(project_root: Path) -> list[tuple[str, str]]:
    """
    Scan project_root/segmented/ for directories containing mask files.

    Used by tracking to find available segmentation outputs to track.

    Args:
        project_root: Project root directory path

    Returns:
        List of (display_name, relative_path) tuples for directories with masks.
        relative_path is relative to project_root (e.g., "segmented/Raw_Denoised_2d_stitched")
    """
    mask_dirs: list[tuple[str, str]] = []

    segmented_root = project_root / "segmented"
    if not segmented_root.exists():
        return mask_dirs

    # Scan for subdirectories containing mask files
    for subdir in segmented_root.iterdir():
        if not subdir.is_dir():
            continue

        # Skip tracked directories (they contain output, not input masks)
        if subdir.name.endswith("_tracked"):
            continue

        # Check if this directory (or its scene subdirectories) contains mask files
        has_masks = any(subdir.rglob("*_cp_masks*.tif")) or any(subdir.rglob("*_cp_masks*.tiff"))

        if has_masks:
            display_name = get_display_name(subdir.name)
            relative_path = f"segmented/{subdir.name}"
            mask_dirs.append((display_name, relative_path))

    # Sort by display name
    mask_dirs.sort(key=lambda x: x[0])

    return mask_dirs


def folder_present(preproc_dir: Path, target_folder: str) -> bool:
    """True when ``target_folder`` (or its ``_Crop`` variant) exists under ``preproc_dir``."""
    return (preproc_dir / target_folder).is_dir() or (preproc_dir / f"{target_folder}_Crop").is_dir()


def sole_denoised_folder(preproc_dir: Path) -> Path | None:
    """Return the one denoised stage folder under ``preproc_dir``, or None.

    None when there is no denoised folder or more than one — an ambiguous choice
    must stay an error the user resolves, never a guess.
    """
    if not preproc_dir.is_dir():
        return None
    matches = [d for d in sorted(preproc_dir.iterdir()) if d.is_dir() and "denoised" in d.name.lower()]
    return matches[0] if len(matches) == 1 else None


def resolve_stage_input_dir(
    project_root: Path,
    input_source: str,
    *,
    use_cropped: bool = True,
    scene: str | None = None,
) -> Path | None:
    """Directory a stage should read for ``input_source``, or None if unresolvable.

    THE single resolution rule, shared by the CLI batch loop and
    ``find_all_input_files`` so the headless path cannot drift from the GUI.
    ``find_all_input_files`` used to look only for a top-level ``Denoised/`` and
    ``Raw/``, a layout the TIFF-folder pipeline never produces -- it writes
    ``preprocessed/<chain>_Crop/<scene>/`` -- so headless segmentation fell
    through to the raw acquisition folder and died on filenames with no ``_T``
    token, while the GUI resolved the same project fine.

    Order:
      1. the folder ``input_source`` maps to (crop variant preferred),
      2. a literal subdirectory named ``input_source`` (hand-edited CSVs),
      3. for a denoised source, the sole denoised folder -- the denoise stage
         names its output after the chain it RAN, which need not match the label
         picked in the UI (a fixed-offset run yields
         ``FixedOffsetCorrected_AttenuationCorrected_Denoised``, not the
         ``BROffsetCorrected_...`` that "Black Ref + ..." maps to).

    Descends into the scene subdirectory when one is present, because every
    stage globs a single directory non-recursively.
    """
    preproc = Path(project_root) / "preprocessed"
    if not preproc.is_dir():
        return None

    source = str(input_source or "").strip()
    target = INPUT_SOURCE_TO_FOLDER.get(source, "")

    candidates: list[str] = []
    if target:
        candidates += [f"{target}_Crop", target] if use_cropped else [target, f"{target}_Crop"]
    if source:
        candidates += [f"{source}_Crop", source] if use_cropped else [source, f"{source}_Crop"]

    resolved: Path | None = next((preproc / c for c in candidates if (preproc / c).is_dir()), None)
    if resolved is None and "denoised" in f"{source} {target}".lower():
        resolved = sole_denoised_folder(preproc)
    if resolved is None:
        return None

    scene_dirs = sorted(d for d in resolved.iterdir() if d.is_dir() and _SCENE_SUBDIR_RE.search(d.name))
    if scene:
        # A scene selector is a bare index ("0"), an S-prefixed one ("S0"), a
        # full folder name, or a comma-separated list of those; the first listed
        # scene that exists wins.
        for wanted in (t.strip() for t in str(scene).split(",")):
            index = re.fullmatch(r"[Ss]?(\d+)", wanted)
            match = next(
                (
                    d
                    for d in scene_dirs
                    if d.name == wanted or (index is not None and d.name.endswith(f"_S{index.group(1)}"))
                ),
                None,
            )
            if match is not None:
                return match
    if len(scene_dirs) == 1:
        return scene_dirs[0]
    return resolved


SCENE_IN_FILENAME_RE = re.compile(r"^(?P<scene>.+_S\d+)_C\d+_T\d+", re.IGNORECASE)


def sole_scene_from_filenames(input_dir: Path) -> str | None:
    """Scene name shared by every canonical TIFF directly inside ``input_dir``.

    Returns ``None`` when the folder holds no canonical files, when none carry a
    scene, or when they disagree -- a mixed folder must not be collapsed into one
    scene, because that would silently merge two scenes' timepoints.

    Shared by the preprocessing scene walk and the napari viewer's position
    discovery so a flat stage folder resolves to the same scene name in both.
    """
    names = scenes_in_filenames(input_dir)
    return names.pop() if len(names) == 1 else None


def scenes_in_filenames(input_dir: Path) -> set[str]:
    """Every scene name carried by a canonical TIFF directly inside ``input_dir``.

    Lets a caller tell a folder with NO scene token (empty set) from one that mixes
    several scenes (more than one), which :func:`sole_scene_from_filenames` reports
    identically as ``None``.
    """
    if not input_dir.is_dir():
        return set()
    names = set()
    for f in input_dir.iterdir():
        if not f.is_file() or f.suffix.lower() not in (".tif", ".tiff"):
            continue
        m = SCENE_IN_FILENAME_RE.match(f.name)
        if m:
            names.add(m.group("scene"))
    return names
