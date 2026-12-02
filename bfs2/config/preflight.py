"""Check a configuration before any stage runs: the start-of-stage checks, run up front.

``bfs batch`` validates each stage only when it reaches it, so a run that preprocesses
and predicts label-free channels for half an hour can still die at segmentation on a
parameter nobody set. :func:`preflight` runs, without executing anything, the checks
every enabled stage performs at start (the shared validators below are the ones the
stages themselves call, so the two cannot drift), and simulates the stage chain: which
folders and channels each stage will write, so a later stage pointed at an input no
earlier stage produces is caught too.

Every problem it can fix comes back as a concrete ``parameter -> value`` with a reason,
from the same rules the GUI pages apply (:mod:`bfs2.config.param_resolution`).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from bfs2.config.param_resolution import (
    DerivedParam,
    label_free_channel_indices,
    resolve_dependent_params,
)
from bfs2.config.stages import PIPELINE_STAGES
from bfs2.utils.folder_naming import (
    PREPROC_DISPLAY_NAMES,
    PREPROC_SOURCE_FOLDERS,
    is_label_free_source,
    resolve_seg_input_source,
)

Severity = Literal["error", "warning"]

#: How segmentation picked its nuclei channel (see :func:`nuclei_segmentation_channel`).
NucleiRoute = Literal["label_free", "merged", "nuclei"]


class MissingParamError(ValueError):
    """A stage cannot start: a parameter it needs has no value."""


# ---------------------------------------------------------------- shared validators
def _text(params: dict[str, Any], key: str) -> str | None:
    """The value as ``bfs batch`` reads it: stripped, and None when blank or absent."""
    raw = params.get(key)
    if raw is None:
        return None
    value = str(raw).strip()
    return value or None


def _flag(params: dict[str, Any], key: str, default: bool = False) -> bool:
    value = _text(params, key)
    return default if value is None else value.lower() in ("true", "1", "yes")


def cuda_available() -> bool:
    """True when PyTorch sees a CUDA device (Cellpose segments on it); False without one or without torch."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - no torch, or a broken CUDA install, both mean CPU
        return False


def nuclei_segmentation_channel(params: dict[str, Any], input_source: str | None) -> tuple[int, NucleiRoute]:
    """The channel segmentation reads nuclei from, and why. Raises MissingParamError when unset.

    A Label-Free input reads ``lf_nuclei_channel_index``; dual nuclei mode reads the merged
    channel preprocessing writes; otherwise ``nuclei_channel_index``. ``bfs batch`` and the
    preflight both call this, so the preflight reports exactly what the stage would.
    """
    from bfs2.config.params_io import resolve_merged_nuclei_channel_index

    route: NucleiRoute
    if is_label_free_source(input_source):
        raw, route = _text(params, "lf_nuclei_channel_index"), "label_free"
    elif (merged := resolve_merged_nuclei_channel_index(params)) is not None:
        raw, route = str(merged), "merged"
    else:
        raw, route = _text(params, "nuclei_channel_index"), "nuclei"
    if raw is None:
        raise MissingParamError(
            "Missing required processing_parameters.csv value for nuclei_channel_index "
            "(or lf_nuclei_channel_index when using Label-Free input)."
        )
    return int(raw), route


# ---------------------------------------------------------------- report types
@dataclass(frozen=True)
class PreflightIssue:
    """A problem a stage would hit, and the changes that fix it (empty when it needs a choice)."""

    severity: Severity
    stage: str
    message: str
    fixes: tuple[DerivedParam, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "stage": self.stage,
            "message": self.message,
            "fixes": [asdict(f) for f in self.fixes],
        }


@dataclass(frozen=True)
class PlannedOutput:
    """What one enabled stage will write: a folder under the project and the channels in it."""

    stage: str
    folder: str
    channels: tuple[int, ...] = ()
    note: str = ""


@dataclass
class PreflightReport:
    stages: list[str]
    issues: list[PreflightIssue] = field(default_factory=list)
    chain: list[PlannedOutput] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    def fixes(self) -> list[DerivedParam]:
        """Every concrete fix, once per parameter (the first issue that names it wins)."""
        chosen: dict[str, DerivedParam] = {}
        for issue in self.issues:
            for fix in issue.fixes:
                chosen.setdefault(fix.key, fix)
        return list(chosen.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ok,
            "stages": self.stages,
            "errors": [i.to_dict() for i in self.issues if i.severity == "error"],
            "warnings": [i.to_dict() for i in self.issues if i.severity == "warning"],
            "fixes": [asdict(f) for f in self.fixes()],
            "chain": [asdict(p) for p in self.chain],
        }


# ---------------------------------------------------------------- stage chain
def _channel_count(params: dict[str, Any]) -> int:
    try:
        return max(int(float(_text(params, "channel_count") or 0)), 0)
    except ValueError:
        return 0


def _dual_nuclei_merge(params: dict[str, Any]) -> tuple[int, int, int] | None:
    """``(primary, secondary, merged)`` channels when dual nuclei mode merges, else None.

    The merged index comes from the rule preprocessing merges by and segmentation reads by.
    """
    from bfs2.config.params_io import dual_nuclei_channels, resolve_merged_nuclei_channel_index

    channels = dual_nuclei_channels(params)
    merged = resolve_merged_nuclei_channel_index(params)
    if channels is None or merged is None:
        return None
    return (channels[0], channels[1], merged)


def _acquired_channels(params: dict[str, Any]) -> tuple[int, ...]:
    from bfs2.config.params_io import parse_channel_filter

    count = _channel_count(params)
    # Extraction's rule: a selection it cannot parse (e.g. 'C3', '0;3') extracts every channel.
    picked = parse_channel_filter(_text(params, "channels_to_process") or "all")
    if picked and (dual := _dual_nuclei_merge(params)):
        # Preprocessing adds both nuclei channels to an explicit list, so the merge has
        # both to combine (orchestrator._ensure_dual_nuclei_stage_channels).
        picked |= set(dual[:2])
    if picked and _flag(params, "label_free_enabled") and _raw_is_staged_tiff_input(params):
        # The TIFF route then adds the brightfield channel, which its injection puts in a bare list only
        # ('9', not '[9]'); run the route's own injections in its order (orchestrator._process_tiff_directory).
        from bfs2.preprocessing.orchestrator import _ensure_dual_nuclei_stage_channels, _ensure_label_free_bf_channel

        route = dict(params)
        _ensure_dual_nuclei_stage_channels(route)
        _ensure_label_free_bf_channel(route, True)
        picked = parse_channel_filter(route["channels_to_process"])
    if picked and count:
        # Extraction then keeps the channels the data has, and extracts every channel when
        # none of them is in range (raw_extraction._resolve_channels_to_process).
        picked = {c for c in picked if 0 <= c < count} or None
        # TIFF staging has no such fallback and stages nothing (stage_tiff_folder_to_canonical).
        if picked is None and _raw_is_staged_tiff_input(params):
            return ()
    if picked is None:
        return tuple(range(count))
    return tuple(sorted(picked))


def _denoise_writes_nuclei_pair(params: dict[str, Any]) -> bool:
    """Whether ``denoise_channels`` gives the denoised folder both channels the dual nuclei merge combines.

    Preprocessing adds both nuclei channels to a list of channel indices, and 'all' holds them
    already. Denoise reads any other value as written and denoises at most C0: it fails on
    'none' or 'C0', and an empty value is not expanded.
    """
    from bfs2.config.params_io import parse_channel_filter

    text = _text(params, "denoise_channels")
    return text is not None and (text.lower() == "all" or bool(parse_channel_filter(text)))


def planned_preprocess_outputs(params: dict[str, Any]) -> list[PlannedOutput]:
    """The ``preprocessed/`` folders the enabled preprocessing steps write, and their channels.

    Mirrors the orchestrator's stage list (save_raw / extraction or black reference,
    z-attenuation, denoise, label-free, then the dual nuclei merge) and its folder names.
    """
    suffix = "_Crop" if _flag(params, "crop_enabled") else ""
    channels = _acquired_channels(params)
    blackref = _flag(params, "blackref_enabled")
    base = (
        ("BROffsetCorrected" if (_text(params, "blackref_mode") or "offset") == "image" else "FixedOffsetCorrected")
        if blackref
        else "Raw"
    )
    bases: list[str] = []
    if _flag(params, "save_raw") or not blackref:
        bases.append("Raw")
    if blackref:
        bases.append(base)
    last = base
    if _flag(params, "zatt_enabled"):
        last = f"{base}_AttenuationCorrected"
        bases.append(last)
    if _flag(params, "denoise_enabled"):
        from bfs2.utils.folder_naming import INPUT_SOURCE_TO_FOLDER

        override = INPUT_SOURCE_TO_FOLDER.get(_text(params, "denoise_input_source") or "auto", "")
        # The denoise step honours an override only when that folder exists; otherwise it
        # falls back to the toggles' chain (orchestrator, stage "denoise").
        source = override if override in bases else last
        bases.append(f"{source}_Denoised")
    planned = [PlannedOutput("preprocess", f"preprocessed/{name}{suffix}", channels) for name in bases]
    dual = _dual_nuclei_merge(params)
    # A denoised last folder holds only the channels denoise_channels lets denoise write.
    denoised_inputs = not _flag(params, "denoise_enabled") or _denoise_writes_nuclei_pair(params)
    if dual and {dual[0], dual[1]} <= set(channels) and denoised_inputs:
        # The merge runs after every other step and writes its channel into the last step's
        # folder only (orchestrator._run_dual_nuclei_merge).
        primary, secondary, merged = dual
        final = planned[-1]
        planned[-1] = PlannedOutput(
            final.stage,
            final.folder,
            tuple(sorted({*final.channels, merged})),
            f"C{merged} is the dual nuclei merge of C{primary} and C{secondary}",
        )
    if _flag(params, "label_free_enabled"):
        nuclei, cell = label_free_channel_indices(_channel_count(params))
        which = (_text(params, "lf_models_to_run") or "both").lower()
        lf_channels = tuple(c for c, model in ((nuclei, "nuclei"), (cell, "cell")) if which in ("both", model))
        planned.append(
            PlannedOutput(
                "preprocess",
                f"preprocessed/LabelFree{suffix}",
                lf_channels,
                "predicted nuclei C<channel_count>, cell C<channel_count + 1>",
            )
        )
    return planned


def _available_folders(planned: Sequence[PlannedOutput], project_root: Path | None) -> dict[str, tuple[int, ...]]:
    """Preprocessed folder name (no ``_Crop``) -> channels, from this run's plan and from disk."""
    folders: dict[str, tuple[int, ...]] = {}
    root = project_root / "preprocessed" if project_root else None
    if root is not None and root.is_dir():
        for child in root.iterdir():
            if child.is_dir():
                folders.setdefault(child.name.removesuffix("_Crop"), ())
    for output in planned:
        folders[Path(output.folder).name.removesuffix("_Crop")] = output.channels
    return folders


def _source_fix(key: str, current: str | None, folders: dict[str, tuple[int, ...]]) -> tuple[DerivedParam, ...]:
    """Point an input source at the most processed fluorescence folder that will exist."""
    fluorescent = [name for name in folders if name != "LabelFree" and name in PREPROC_DISPLAY_NAMES]
    if not fluorescent:
        return ()
    best = max(fluorescent, key=lambda name: (name.endswith("_Denoised"), name.count("_"), name != "Raw"))
    return (
        DerivedParam(
            key,
            PREPROC_DISPLAY_NAMES[best],
            f"'{current}' names a folder no enabled step writes; the enabled preprocessing writes "
            f"{', '.join(sorted(folders))}.",
        ),
    )


def _first_paragraph(exc: Exception) -> str:
    return str(exc).split("\n\n", 1)[0]


def _fixes_for(derived: dict[str, DerivedParam], keys: Iterable[str]) -> tuple[DerivedParam, ...]:
    return tuple(derived[k] for k in keys if k in derived)


# ---------------------------------------------------------------- the checks
def _check_input(params: dict[str, Any], issues: list[PreflightIssue]) -> None:
    from bfs2.config.params_io import parse_channel_filter

    if (_text(params, "input_mode") or "Single Path") == "CSV File of Paths":
        listing = _text(params, "file_list_csv") or _text(params, "raw")
        if not listing or not Path(listing).is_file():
            issues.append(
                PreflightIssue("error", "preprocess", "The input is a file list, but file_list_csv is empty.")
            )
        return
    raw = _text(params, "raw")
    selection = _text(params, "channels_to_process") or "all"
    if raw is None:
        issues.append(
            PreflightIssue("error", "preprocess", "No input: raw is empty. Set it to the image file or folder.")
        )
    elif "://" not in raw and not Path(raw).exists():
        issues.append(PreflightIssue("error", "preprocess", f"The input {raw} does not exist."))
    elif Path(raw).is_file() and Path(raw).name.lower().endswith((".tif", ".tiff")):
        # Preprocessing reads TIFFs by folder: it stages the whole folder under the FOLDER's
        # name, and segmentation then finds no '<file>_S*' scene for the file.
        folder = str(Path(raw).parent)
        issues.append(
            PreflightIssue(
                "error",
                "preprocess",
                f"raw names one TIFF file ({Path(raw).name}). BFS2 reads TIFFs as a folder (it already processes "
                f"every TIFF in {folder}) and names the outputs after the folder, so the later stages would not "
                "find this file's scene.",
                (DerivedParam("raw", folder, "TIFF inputs are read as their folder."),),
            )
        )
    elif parse_channel_filter(selection) and not _acquired_channels(params):
        # Only TIFF staging plans no channel for an explicit list; extraction falls back to every channel.
        count = _channel_count(params)
        issues.append(
            PreflightIssue(
                "error",
                "preprocess",
                f"channels_to_process={selection} keeps none of the channels the TIFF folder {raw} holds "
                f"(C0-C{count - 1}). TIFF staging, unlike ND2/CZI extraction, then stages no channel instead of "
                f"every channel, so preprocessing writes no images. Set channels_to_process to all, or to indices "
                f"from 0 to {count - 1}.",
            )
        )


def _check_denoise_environment(params: dict[str, Any], issues: list[PreflightIssue]) -> None:
    """Denoise runs Cellpose 3 in its own environment; find it the way the denoise step does."""
    from bfs2.preprocessing.denoise import resolve_cp3_python_from_params

    python, env_name = resolve_cp3_python_from_params(params)
    env_type = (_text(params, "cp3_env_type") or "conda").lower()
    if python or (env_type == "conda" and env_name):
        return
    issues.append(
        PreflightIssue(
            "error",
            "preprocess",
            "denoise_enabled is on, but the Cellpose 3 environment it runs in was not found "
            f"(cp3_env_type={env_type}, cp3_env_name={env_name or ''}, cp3_env_path={_text(params, 'cp3_env_path') or ''}). "
            "Set cp3_python or cp3_env_path to an installed bfs2-cp3 environment, or switch denoise_enabled off "
            "and read a non-denoised input source.",
        )
    )


def _check_dual_nuclei(params: dict[str, Any], issues: list[PreflightIssue]) -> None:
    """The dual nuclei merge needs two different nuclei channels the data has; without them it is skipped."""
    if not _flag(params, "nuclei_merge_enabled"):
        return
    dual = _dual_nuclei_merge(params)
    if dual is None:
        issues.append(
            PreflightIssue(
                "error",
                "preprocess",
                "nuclei_merge_enabled is on, but the merge needs two different nuclei channels "
                f"(nuclei_channel_index={_text(params, 'nuclei_channel_index') or 'empty'}, "
                f"nuclei_channel_index_secondary={_text(params, 'nuclei_channel_index_secondary') or 'empty'}), "
                "so preprocessing would skip it and segmentation would read one nuclei channel. Set "
                "nuclei_channel_index_secondary to the second nuclei channel, or turn nuclei_merge_enabled off.",
            )
        )
        return
    primary, secondary, merged = dual
    count = _channel_count(params)
    absent = [c for c in (primary, secondary) if count and c >= count]
    if absent:
        issues.append(
            PreflightIssue(
                "error",
                "preprocess",
                f"The dual nuclei merge combines C{primary} and C{secondary}, but the data has {count} channel(s) "
                f"(C0-C{count - 1}), so preprocessing writes no C{', C'.join(map(str, absent))} and cannot write "
                f"the merged channel C{merged} that segmentation reads. Set nuclei_channel_index and "
                "nuclei_channel_index_secondary to the two nuclei channels.",
            )
        )
    if _flag(params, "denoise_enabled") and not _denoise_writes_nuclei_pair(params):
        issues.append(
            PreflightIssue(
                "error",
                "preprocess",
                f"denoise_channels={_text(params, 'denoise_channels') or 'empty'} leaves the dual nuclei merge "
                f"without its inputs: the merge combines C{primary} and C{secondary} in the denoised folder, and "
                "denoise writes both only for 'all' or a list of channel indices, to which preprocessing adds them. "
                f"Set denoise_channels to all, or to a list such as {primary},{secondary}.",
            )
        )


def _has_models(folder: Path) -> bool:
    try:
        return folder.is_dir() and any(child.is_dir() for child in folder.iterdir())
    except OSError:
        return False


def _check_segmentation_device(params: dict[str, Any], issues: list[PreflightIssue]) -> None:
    """Cellpose runs on the GPU seg_use_gpu asks for, and fails every file when there is none."""
    if not _flag(params, "seg_use_gpu", default=True) or cuda_available():
        return
    issues.append(
        PreflightIssue(
            "error",
            "segment",
            "seg_use_gpu is on, but PyTorch sees no CUDA device on this computer, so segmentation fails on every "
            "file ('No CUDA GPUs are available'). pipeline_use_gpu does not change it.",
            (DerivedParam("seg_use_gpu", "False", "No CUDA device on this computer: segmentation runs on the CPU."),),
        )
    )


def _check_segmentation_models(params: dict[str, Any], issues: list[PreflightIssue]) -> None:
    """A Cellpose model named by URL must be well formed and cached or reachable; nothing is downloaded."""
    from bfs2.segmentation.model_urls import is_model_url, model_url_problem

    for run_key, model_key in (("seg_run_nuclei", "seg_model_nuc"), ("seg_run_cyto", "seg_model_cyto")):
        value = _text(params, model_key)
        if value and is_model_url(value) and _flag(params, run_key, default=True):
            problem = model_url_problem(value)
            if problem:
                issues.append(PreflightIssue("error", "segment", f"{model_key}: {problem}"))


def _check_label_free_models(params: dict[str, Any], project_root: Path | None, issues: list[PreflightIssue]) -> None:
    """The label-free models must be where ``bfs batch`` looks: a relative dir resolves under the project."""
    configured = _text(params, "label_free_model_dir") or "models/labelfree"
    variant = _text(params, "lf_model_variant") or ""

    def found_under(base: Path) -> bool:
        return _has_models(base / configured / variant)

    if Path(configured).is_absolute() or project_root is None:
        if found_under(Path()) or found_under(Path.cwd()):
            return
        elsewhere = None
    else:
        if found_under(project_root):
            return
        # bfs batch runs in the project folder, so the install's models/labelfree (which the
        # GUI finds from its own working directory) is not found by a relative path.
        install_root = Path(__file__).resolve().parents[2]
        elsewhere = next((base / configured for base in (Path.cwd(), install_root) if found_under(base)), None)
    issues.append(
        PreflightIssue(
            "error",
            "preprocess",
            f"Label-free prediction is enabled but bfs batch finds no models in '{configured}'"
            + (f" (variant {variant})" if variant else "")
            + (
                f"; they are in {elsewhere}."
                if elsewhere
                else ". Put config.yaml + model.ckpt in its nuclei/ and cell/ folders, or set label_free_model_dir."
            ),
            (DerivedParam("label_free_model_dir", str(elsewhere), "The folder that holds the label-free models."),)
            if elsewhere
            else (),
        )
    )


def _raw_is_canonical(params: dict[str, Any]) -> bool:
    """Whether ``raw`` is a folder already in BFS2's per-channel layout, which segmentation reads as is."""
    raw = _text(params, "raw")
    return bool(raw) and Path(raw).is_dir() and any(Path(raw).glob("*_C*_T*.tif"))


def _raw_is_staged_tiff_input(params: dict[str, Any]) -> bool:
    """Whether preprocessing stages ``raw`` with TIFF staging rather than ND2/CZI extraction.

    The TIFF route's own rule (orchestrator._ensure_canonical_tiff_input): a TIFF folder or file
    not yet in the canonical layout. A file list's rows are not known here.
    """
    from bfs2.preprocessing.orchestrator import _is_canonical_tiff_layout
    from bfs2.preprocessing.raw_extraction import _is_tiff_folder_source

    raw = _text(params, "raw")
    if raw is None or (_text(params, "input_mode") or "Single Path") == "CSV File of Paths":
        return False
    return _is_tiff_folder_source(Path(raw)) and not _is_canonical_tiff_layout(Path(raw))


def _check_segment(
    params: dict[str, Any],
    folders: dict[str, tuple[int, ...]],
    derived: dict[str, DerivedParam],
    chain: list[PlannedOutput],
    issues: list[PreflightIssue],
    *,
    reads_raw: bool = False,
) -> None:
    """``reads_raw``: nothing is preprocessed, so bfs batch reads ``raw`` itself and skips the source lookup."""
    from bfs2.config.voxel_sampling import resolve_anisotropy_ratio

    count = _channel_count(params)
    # auto (the registry default) reads the folder the enabled preprocessing writes, as bfs batch resolves it.
    source = _text({"seg_nuclei_input_source": resolve_seg_input_source(params)}, "seg_nuclei_input_source")
    target = PREPROC_SOURCE_FOLDERS.get(source or "", source or "")
    if source is None:
        issues.append(PreflightIssue("error", "segment", "seg_nuclei_input_source is empty."))
    elif reads_raw:
        # bfs batch leaves input_source unset and reads the raw folder with nuclei_channel_index.
        source, target = None, "raw input"
    elif target not in folders:
        denoised = [name for name in folders if name.endswith("_Denoised")]
        if len(denoised) == 1 and target.endswith("_Denoised"):
            # bfs batch falls back to the only denoised folder (cli: _sole_denoised_folder).
            target = denoised[0]
        else:
            hint = " (needs denoise_enabled)" if target.endswith("_Denoised") else ""
            hint = " (needs label_free_enabled)" if target == "LabelFree" else hint
            issues.append(
                PreflightIssue(
                    "error",
                    "segment",
                    f"seg_nuclei_input_source '{source}' reads preprocessed/{target}, which no enabled step "
                    f"writes{hint}.",
                    () if target == "LabelFree" else _source_fix("seg_nuclei_input_source", source, folders),
                )
            )
    # bfs batch resolves the nuclei channel whether or not seg_run_nuclei is on (cell-only runs too).
    if source is not None or reads_raw:
        try:
            index, route = nuclei_segmentation_channel(params, source)
        except MissingParamError as exc:
            keys = ("channel_count", "lf_nuclei_channel_index") if is_label_free_source(source) else ()
            fixes = _fixes_for(derived, keys)
            if not fixes and not is_label_free_source(source):
                names = [f"C{i}={params.get(f'ch{i}_name') or '?'}" for i in range(count)]
                exc = MissingParamError(
                    f"{exc} Choose the channel that holds the nuclei"
                    + (f" ({', '.join(names)})." if names else " (inspect the data for its channels).")
                )
            issues.append(PreflightIssue("error", "segment", str(exc), fixes))
        except ValueError as exc:
            issues.append(PreflightIssue("error", "segment", f"The nuclei channel is not a number: {exc}"))
        else:
            available = folders.get(target)
            # The folder the dual nuclei merge writes its channel into (the last step's only).
            holder = next((n for n, held in folders.items() if index in held), None) if route == "merged" else None
            if available and index not in available and holder in PREPROC_DISPLAY_NAMES:
                issues.append(
                    PreflightIssue(
                        "error",
                        "segment",
                        f"Dual nuclei mode segments the merged nuclei channel C{index}, which preprocessing writes "
                        f"only to preprocessed/{holder}; seg_nuclei_input_source '{source}' reads "
                        f"preprocessed/{target}.",
                        (
                            DerivedParam(
                                "seg_nuclei_input_source",
                                PREPROC_DISPLAY_NAMES[holder],
                                f"The merged nuclei channel C{index} is written to preprocessed/{holder} only.",
                            ),
                        ),
                    )
                )
            elif available and index not in available:
                fixes = _fixes_for(derived, ("lf_nuclei_channel_index",)) if route == "label_free" else ()
                issues.append(
                    PreflightIssue(
                        "error",
                        "segment",
                        f"Segmentation reads nuclei from C{index} in preprocessed/{target}, which will hold "
                        f"C{', C'.join(map(str, available))} only.",
                        fixes,
                    )
                )
            method = _text(params, "seg_nuclei_method") or "3d_flows"
            chain.append(PlannedOutput("segment", f"segmented/{target}_{method}", (index,), f"nuclei from {route}"))
    if _flag(params, "seg_run_cyto"):
        cell_source = _text(
            {"seg_cell_input_source": resolve_seg_input_source(params, "seg_cell_input_source")},
            "seg_cell_input_source",
        )
        cell_target = PREPROC_SOURCE_FOLDERS.get(cell_source or "", cell_source or "")
        if cell_target not in folders and not reads_raw:
            issues.append(
                PreflightIssue(
                    "error",
                    "segment",
                    f"seg_cell_input_source '{cell_source}' reads preprocessed/{cell_target}, which no enabled step "
                    "writes.",
                    () if cell_target == "LabelFree" else _source_fix("seg_cell_input_source", cell_source, folders),
                )
            )
        if not is_label_free_source(cell_source) and _text(params, "cyto_channel_index") is None:
            issues.append(
                PreflightIssue(
                    "warning",
                    "segment",
                    "Cell segmentation is on but cyto_channel_index is empty; bfs batch then reads C1.",
                )
            )
    if _flag(params, "seg_structure_enable"):
        from bfs2.segmentation.structure_segmentation import parse_structure_channels

        structure_source = _text(params, "seg_structure_input_source") or "Raw (no preprocessing)"
        structure_target = PREPROC_SOURCE_FOLDERS.get(structure_source, "")
        channels = parse_structure_channels(params)
        if structure_target not in folders:
            issues.append(
                PreflightIssue(
                    "error",
                    "segment",
                    f"Structure segmentation reads '{structure_source}' (preprocessed/{structure_target}), which no "
                    "enabled step writes; bfs batch would skip structure segmentation.",
                    _source_fix("seg_structure_input_source", structure_source, folders),
                )
            )
        if not channels:
            issues.append(
                PreflightIssue(
                    "error",
                    "segment",
                    "Structure segmentation is on but no channel is chosen: set seg_structure_channels to the "
                    "channel names (or indices) to segment; bfs batch would skip it.",
                )
            )
    if not _flag(params, "seg_anisotropy_override"):
        try:
            resolve_anisotropy_ratio(params)
        except ValueError as exc:
            issues.append(
                PreflightIssue(
                    "error",
                    "segment",
                    f"Z anisotropy is unknown: {_first_paragraph(exc)}",
                    _fixes_for(derived, ("voxel_xy_um", "voxel_z_um", "anisotropy_ratio")),
                )
            )


def _check_track(
    params: dict[str, Any],
    stages: Sequence[str],
    derived: dict[str, DerivedParam],
    project_root: Path | None,
    chain: list[PlannedOutput],
    issues: list[PreflightIssue],
) -> None:
    from bfs2.config.voxel_sampling import resolve_track_z_scale

    try:
        resolve_track_z_scale(params)
    except ValueError as exc:
        issues.append(
            PreflightIssue(
                "error",
                "track",
                f"Tracking needs the Z scale: {_first_paragraph(exc)}",
                _fixes_for(derived, ("voxel_xy_um", "voxel_z_um", "anisotropy_ratio")),
            )
        )
    if _flag(params, "track_physical_units") and _text(params, "voxel_xy_um") is None:
        issues.append(
            PreflightIssue(
                "error",
                "track",
                "track_physical_units is on but voxel_xy_um is empty.",
                _fixes_for(derived, ("voxel_xy_um",)),
            )
        )
    segmented = project_root / "segmented" if project_root else None
    if "segment" not in stages and not (segmented and segmented.is_dir()):
        issues.append(
            PreflightIssue("error", "track", "Tracking needs segmentation masks: none exist yet, so run segment too.")
        )
    masks = next((p.folder for p in chain if p.stage == "segment"), "segmented/<existing masks>")
    chain.append(PlannedOutput("track", f"{masks}_tracked", note="tracks the nuclei masks"))


def preflight(
    params: dict[str, Any],
    stages: Sequence[str],
    *,
    project_root: Path | str | None = None,
    metadata: dict[str, Any] | None = None,
    required: dict[str, dict[str, bool]] | None = None,
) -> PreflightReport:
    """Run every enabled stage's start-of-stage checks against ``params`` without running anything.

    ``stages`` are the stages the run will execute, in any order. ``project_root`` lets a
    stage that is not in this run read the outputs an earlier run left on disk.
    ``metadata`` (the Load Data page's dict, see :func:`param_resolution.ui_metadata`)
    supplies the values the fixes derive from the file. ``required`` overrides the
    per-stage ``require_param`` keys discovered from the CLI source (for tests).
    """
    from bfs2.tuning.analyze import discover_required_params

    root = Path(project_root) if project_root else None
    ordered = [s for s in PIPELINE_STAGES if s in set(stages)]
    report = PreflightReport(stages=ordered)
    derived = {d.key: d for d in resolve_dependent_params(params, metadata)}
    unknown = sorted(set(stages) - set(PIPELINE_STAGES))
    if unknown:
        report.issues.append(PreflightIssue("error", "pipeline", f"Unknown stage(s): {', '.join(unknown)}."))

    required = required if required is not None else discover_required_params()
    for stage in ordered:
        for key, unconditional in sorted(required.get(stage, {}).items()):
            if unconditional and _text(params, key) is None and key not in derived:
                report.issues.append(
                    PreflightIssue("error", stage, f"'{key}' has no value; bfs batch stops at the {stage} stage.")
                )

    if "preprocess" in ordered:
        _check_input(params, report.issues)
        report.chain.extend(planned_preprocess_outputs(params))
        if _flag(params, "label_free_enabled"):
            _check_label_free_models(params, root, report.issues)
        if _flag(params, "denoise_enabled"):
            _check_denoise_environment(params, report.issues)
        _check_dual_nuclei(params, report.issues)
    folders = _available_folders(report.chain if "preprocess" in ordered else [], root)
    reads_raw = "segment" in ordered and not folders and _raw_is_canonical(params)
    if "segment" in ordered and not folders and not reads_raw:
        # Nothing preprocessed on disk and preprocess not in this run: bfs batch then segments the raw
        # input itself, which only works for a folder already in BFS2's <stem>_C<n>_T<t>.tif layout.
        report.issues.append(
            PreflightIssue(
                "error",
                "segment",
                "Segmentation reads preprocessed images, and none exist yet in this project: add preprocess "
                "to the stages of this run (bfs batch would find no '_C<n>_' TIFFs in the raw input).",
            )
        )
    elif "segment" in ordered:
        _check_segment(params, folders, derived, report.chain, report.issues, reads_raw=reads_raw)
    if "segment" in ordered:
        _check_segmentation_device(params, report.issues)
        _check_segmentation_models(params, report.issues)
    if "track" in ordered:
        _check_track(params, ordered, derived, root, report.chain, report.issues)
    if "plugins" in ordered and _text(params, "plugin_selected") is None:
        report.issues.append(
            PreflightIssue("warning", "plugins", "plugin_selected is empty, so the plugins stage does nothing.")
        )
    # A fix the resolver would make on its own is worth applying even when nothing failed
    # because of it (e.g. a stale label-free index): list it once, as a warning.
    named = {f.key for issue in report.issues for f in issue.fixes}
    stale = [d for k, d in derived.items() if k not in named and _text(params, k) not in (None, d.value)]
    if stale:
        report.issues.append(
            PreflightIssue(
                "warning",
                "pipeline",
                "Saved values disagree with the values BFS2 derives from the data: "
                + ", ".join(f"{d.key}={params.get(d.key)!r}" for d in stale)
                + ".",
                tuple(stale),
            )
        )
    return report


__all__ = [
    "MissingParamError",
    "PlannedOutput",
    "PreflightIssue",
    "PreflightReport",
    "nuclei_segmentation_channel",
    "planned_preprocess_outputs",
    "preflight",
]
