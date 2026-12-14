"""Argument-driven and CSV-backed BFS2 CLI compatibility layer.

This module intentionally **does not** subclass :class:`bfs2.cli.BFS2CLI`.
The direct CLI surface accepts a richer argument set than the legacy stage
methods, so subclass overrides would violate the base method signatures and
fail static type checks.  Instead, this class composes the legacy CLI and
forwards shared batch/postprocess execution helpers to that instance.

Supported flows:

* ``bfs batch params.csv file_list.csv``: CSV-first production batch mode.
* ``bfs <stage> --params-csv params.csv``: reuse a GUI-saved CSV.
* ``bfs <stage> --arg value ...``: build a params dictionary from CLI args.
"""

from __future__ import annotations

import csv
import functools
import logging
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar

import fire
from fire import decorators as fire_decorators
from fire import parser as fire_parser

from bfs2.api import _resolve_classifier_type, load_params_csv
from bfs2.cli import BFS2CLI as _BaseBFS2CLI
from bfs2.cli import _looks_like_absolute_path
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.voxel_sampling import VOXEL_METADATA_KEYS, voxel_file_updates, voxel_follows_file
from bfs2.types.requests import as_literal

logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])

_PARAM_ALIASES: dict[str, str] = {
    "project_dir": "project_root",
    "input": "raw",
    "input_file": "raw",
    "file": "raw",
    "channels": "channels_to_process",
    "black_reference": "blackref_enabled",
    "black_ref": "blackref_enabled",
    "z_attenuation": "zatt_enabled",
    "z_correction": "zatt_enabled",
    "denoise": "denoise_enabled",
    "model": "seg_model_nuc",
    "cellpose_model": "seg_model_nuc",
    "cyto_model": "seg_model_cyto",
    "method": "seg_nuclei_method",
    "track_method_name": "track_method",
    "search_radius": "track_search_radius",
    "gap_frames": "track_gap_frames",
    "min_track_length": "track_min_length",
    "masks_dir": "track_masks_folder",
    "features_path": "cls_features_file",
    "model_path": "cls_model_file",
    "annotations_path": "cls_annotations_file",
    "classifier_type": "cls_model_type",
    "feature_families": "cls_feature_families",
    "output_format": "feature_output_format",
    "measurements": "feat_measurements",
    # post_* is what the postprocess stage reads (bfs2/cli.py); the pp_* spelling these
    # used to map to is registered nowhere and read by nothing.
    "xy_chunk": "post_xy_chunk",
    "z_chunk": "post_z_chunk",
    "clevel": "post_clevel",
    "workers": "post_workers",
    "threads": "post_threads",
    "network_base": "post_network_base",
    "copy_workers": "post_copy_workers",
    "manifest_format": "post_manifest_format",
    "manifest_name": "post_manifest_name",
    "overwrite": "post_overwrite",
}

_EMPTY_CLEAR_KEYS: set[str] = {
    "cls_model_file",
    "cls_annotations_file",
    "cls_features_file",
}

_BOOL_STRINGS = {"true", "false", "yes", "no", "on", "off"}


_VOXEL_SAMPLING_KEYS: tuple[str, ...] = (
    "voxel_xy_um",
    "voxel_z_um",
    "voxel_size_xy_um",
    "voxel_size_z_um",
    "anisotropy_ratio",
)


def _refresh_file_derived_voxels(params: dict[str, Any], input_path: str) -> None:
    """Re-read voxel sizes from ``input_path`` where the CSV's came from another file.

    A GUI-saved CSV records what the image data it was saved from reported
    (``voxel_*_um_from_file``). Running it on a different input must not carry
    that file's sampling over, so values still equal to their record follow
    ``input_path``'s metadata; user overrides and legacy CSVs (no record) are
    left alone. The ratio is derived and is recomputed from the result (#792).
    """
    if not any(voxel_follows_file(params, key) for key, _ in VOXEL_METADATA_KEYS):
        return
    from bfs2.io.metadata_extractor import extract_metadata

    try:
        meta = extract_metadata(input_path)
        file_meta = {"voxel_size_x_um": meta.voxel_size_x_um, "voxel_size_z_um": meta.voxel_size_z_um}
    except Exception as exc:  # noqa: BLE001 -- the stage's own resolver reports missing sampling
        # A TIFF folder that carries only one axis makes extract_metadata raise. Keeping
        # the CSV's values then would run on the other file's sampling for BOTH axes, so
        # take the axis the folder does report and let the missing one clear.
        tiff_meta = _tiff_folder_voxels(input_path) if Path(input_path).is_dir() else None
        if tiff_meta is None:
            # Nothing readable: the file-derived values measure another file, so reusing
            # them is a guess. Clear them (overrides stay) and let the stage's resolver
            # ask for sampling; the records stay, since nothing was read.
            cleared = [key for key, _ in VOXEL_METADATA_KEYS if voxel_follows_file(params, key) and params.get(key)]
            logger.warning(
                "Could not read voxel sizes from %s (%s); cleared %s, which came from %s.",
                input_path,
                exc,
                ", ".join(cleared) or "nothing",
                params.get("raw") or "the params CSV's input",
            )
            for key in cleared:
                params[key] = ""
            file_meta = {}
        else:
            file_meta = tiff_meta
    params.update(voxel_file_updates(file_meta, params, clear_unknown=True))
    try:
        params["anisotropy_ratio"] = str(float(params["voxel_z_um"]) / float(params["voxel_xy_um"]))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        params["anisotropy_ratio"] = ""


def _tiff_folder_voxels(folder: str) -> dict[str, float | None] | None:
    """Voxel sizes the first TIFF of ``folder`` reports, or ``None`` when it reports neither."""
    from bfs2.io.tiff_folder import TiffFolderLayout, read_tiff_voxel_sizes, scan_tiff_folder

    try:
        first = Path(scan_tiff_folder(Path(folder), TiffFolderLayout()).iloc[0]["file_path"])
        detected = read_tiff_voxel_sizes(first)
    except Exception as exc:  # noqa: BLE001 -- the caller falls back to the CSV's values
        logger.debug("Could not read TIFF voxel sizes from %s: %s", folder, exc)
        return None
    voxel_xy = detected.get("x") or detected.get("y")
    if voxel_xy is None and detected.get("z") is None:
        return None
    return {"voxel_size_x_um": voxel_xy, "voxel_size_z_um": detected.get("z")}


def _has_voxel_sampling(params: dict[str, Any]) -> bool:
    """Return True when params already define at least one positive voxel value.

    Used to skip metadata auto-population in :meth:`_build_params_from_cli`
    when the user has explicitly set sampling via CSV / kwargs / overrides.
    """
    for key in _VOXEL_SAMPLING_KEYS:
        raw = params.get(key)
        if raw in (None, "", "None"):
            continue
        try:
            if float(str(raw).strip()) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _normalize_key(key: str) -> str:
    """Normalize CLI/CSV key spelling to underscore form."""
    return str(key).strip().replace("-", "_")


def _canonical_key(key: str) -> str:
    """Return the canonical params-dict key for a CLI argument name."""
    normalized = _normalize_key(key)
    return _PARAM_ALIASES.get(normalized, normalized)


def _to_csv_value(value: Any) -> str:
    """Convert a Python value to the string representation used in CSV params."""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (list, tuple, set)):
        return ",".join(str(v) for v in value)
    return str(value)


def _is_int_like(value: Any) -> bool:
    """Return True when value can be losslessly interpreted as an int."""
    try:
        int(str(value).strip())
        return True
    except (TypeError, ValueError):
        return False


_NUCLEI_METHODS = ("2d_stitched", "3d_flows")


def _check_nuclei_method_flags(overrides: dict[str, Any]) -> None:
    """Reject an invalid ``--use-3d`` / ``--method`` / ``--seg-nuclei-method``, or two that disagree.

    All three write ``seg_nuclei_method``. ``use_3d`` defaults to ``None`` on the commands,
    so only an explicit ``--use-3d`` takes part; otherwise ``--seg-nuclei-method 2d_stitched``
    would be overridden by a default.
    """
    chosen: dict[str, str] = {}
    for key, value in overrides.items():
        normalized = _normalize_key(key)
        if value is None or (isinstance(value, str) and value.strip() == ""):
            continue
        flag = "--" + normalized.replace("_", "-")
        if normalized == "use_3d":
            raw = str(value).strip().lower()
            if not isinstance(value, bool) and raw not in _BOOL_STRINGS:
                raise ValueError(f"{flag}={value!r} is not a boolean. Pass --use-3d true or --use-3d false.")
            chosen[flag] = "3d_flows" if raw in {"true", "yes", "on"} else "2d_stitched"
        elif _canonical_key(normalized) == "seg_nuclei_method":
            chosen[flag] = as_literal(str(value).strip(), _NUCLEI_METHODS, field=flag)
    if len(set(chosen.values())) > 1:
        given = ", ".join(f"{flag} selects {method}" for flag, method in chosen.items())
        raise ValueError(f"Conflicting segmentation method flags: {given}. Pass only one of them.")


#: Spellings the CLI accepts for the nuclei channel. Segmentation reads only
#: ``nuclei_channel_index`` (bfs2/cli.py) and tracking falls back to it, so any of them
#: has to set the channel every stage uses, not just the key it names.
_NUCLEI_CHANNEL_FLAGS = ("nuclei_channel_index", "seg_nuclei_channel_index", "seg_input_channel_index")


def _explicit_nuclei_channel(overrides: dict[str, Any]) -> str:
    """The channel an explicit ``--nuclei-channel-index`` (or another spelling of it) selects, else ``""``.

    Raises when two spellings name different channels, since only one can be segmented.
    """
    given: dict[str, str] = {}
    for key, value in overrides.items():
        normalized = _normalize_key(key)
        if normalized in _NUCLEI_CHANNEL_FLAGS and value is not None and str(value).strip() != "":
            given["--" + normalized.replace("_", "-")] = str(value).strip()
    if len(set(given.values())) > 1:
        named = ", ".join(f"{flag} {value}" for flag, value in given.items())
        raise ValueError(f"Conflicting nuclei channel flags: {named}. Pass only one of them.")
    return next(iter(given.values()), "")


def _channel_index_for_name(name: str, params: dict[str, Any], input_path: str) -> int:
    """Resolve a channel name to its index from the ``ch{i}_name`` params, else the input's metadata.

    Names compare case-insensitively. Direct CLI mode leaves every ``ch{i}_name`` row blank
    unless ``--ch<i>-name`` is passed, so an unmatched name falls back to the channel names
    the input file reports.
    """
    wanted = name.strip().casefold()
    named = {
        int(key[2:-5]): str(value).strip()
        for key, value in params.items()
        if key.startswith("ch") and key.endswith("_name") and key[2:-5].isdigit() and str(value).strip()
    }
    for index, channel_name in sorted(named.items()):
        if channel_name.casefold() == wanted:
            return index
    file_names: list[str] = []
    read_error = ""
    if input_path:
        from bfs2.io.metadata_extractor import extract_metadata
        from bfs2.io.remote_file_utils import redact_url, url_for_display

        try:
            file_names = [str(n) for n in extract_metadata(input_path).channel_names]
        except Exception as exc:  # noqa: BLE001 -- reported in the error below if nothing matches
            # A presigned URL's query string is its credentials; keep it out of the message.
            shown = url_for_display(input_path)
            read_error = f" Could not read channel names from {shown}: {redact_url(str(exc), input_path, shown)}."
    for index, channel_name in enumerate(file_names):
        if channel_name.strip().casefold() == wanted:
            return index
    known = [f"{i}={n}" for i, n in sorted(named.items())] + [
        f"{i}={n}" for i, n in enumerate(file_names) if i not in named
    ]
    raise ValueError(
        f"--channel {name!r} matches no channel name. Known channels: {', '.join(known) or 'none'}.{read_error} "
        "Pass the channel index instead (for example --channel 1), or name it with --ch<i>-name."
    )


def _text_as_typed(*flags: str) -> Callable[[_F], _F]:
    """Fire decorator: every value reaches the command as the text typed, except the boolean ``flags``.

    Fire otherwise evaluates each value as a Python literal, so ``--control_label 1.50`` arrives as
    1.5, ``1_000`` as 1000, ``None`` as None and ``a,b`` as the tuple ``('a', 'b')``: a label no text
    column holds, or a project folder named ``a,b`` read as two. ``flags`` keep Fire's parser, which
    reads ``--verbose`` as True and ``--noverbose`` as False.
    """

    def decorate(fn: _F) -> _F:
        fn = fire_decorators.SetParseFn(str)(fn)
        return fire_decorators.SetParseFns(**dict.fromkeys(flags, fire_parser.DefaultParseValue))(fn)

    return decorate


#: Keys ``install.ps1`` rewrites inside the packaged CSV with absolute paths, so the
#: file's value is more specific than the registry's and has to survive the merge.
_INSTALLER_PATCHED_PARAMS = frozenset({"cp3_python", "cp3_env_path"})


def _default_param_rows() -> list[dict[str, str]]:
    """Canonical parameter rows: the DEFAULT_PARAMS registry, then the packaged CSV.

    The packaged ``config/processing_parameters.csv`` had drifted to a stale subset —
    notably it still spells the postprocess keys ``pp_*`` and carries none of the
    ``post_*`` keys the postprocess stage requires — so seeding direct-CLI runs from it
    alone left them unable to satisfy their own ``require_param`` calls.

    The registry is the base and wins on conflicts — it is what ``ensure_default_params``
    seeds a fresh project with, and the packaged CSV is a checked-in working file that
    still carries one machine's ``project_root`` / ``raw`` paths and debug flags. The
    CSV contributes the rows the registry does not define, plus the two values the
    installer rewrites in place with absolute paths (``install.ps1`` patches the CP3
    interpreter and env path into that file), which must not be clobbered.
    """
    rows: dict[str, dict[str, str]] = {
        str(p["Parameter"]): {
            "Parameter": str(p["Parameter"]),
            "Value": str(p["Value"]),
            "Stage": str(p.get("Stage", "cli")),
            "Description": str(p.get("Description", "")),
        }
        for p in DEFAULT_PARAMS
    }
    csv_path = Path(__file__).resolve().parent / "config" / "processing_parameters.csv"
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row.get("Parameter") or "").strip()
                if key and (key not in rows or key in _INSTALLER_PATCHED_PARAMS):
                    rows[key] = dict(row)
    return list(rows.values())


def _default_params() -> dict[str, str]:
    """Return the packaged parameter defaults keyed by canonical parameter name."""
    return {row.get("Parameter", ""): row.get("Value", "") for row in _default_param_rows() if row.get("Parameter")}


def _param_metadata() -> dict[str, tuple[str, str]]:
    """Return ``parameter -> (stage, description)`` metadata for CSV export."""
    metadata: dict[str, tuple[str, str]] = {}
    for row in _default_param_rows():
        key = row.get("Parameter", "")
        if key:
            metadata[key] = (row.get("Stage", "cli"), row.get("Description", ""))
    return metadata


def _write_params_csv(params: dict[str, Any], output_path: str | Path) -> Path:
    """Write CLI-built params to a GUI-compatible ``processing_parameters.csv``."""
    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = _param_metadata()
    default_order = [row["Parameter"] for row in _default_param_rows() if row.get("Parameter")]
    ordered_keys = [key for key in default_order if key in params]
    ordered_set = set(ordered_keys)
    ordered_keys.extend(sorted(key for key in params if key not in ordered_set))

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Parameter", "Value", "Stage", "Description"])
        writer.writeheader()
        for key in ordered_keys:
            stage, description = metadata.get(key, ("cli", "CLI argument override"))
            writer.writerow(
                {
                    "Parameter": key,
                    "Value": _to_csv_value(params[key]),
                    "Stage": stage,
                    "Description": description,
                }
            )
    return path


class CSVParityBFS2CLI:
    """BFS2 console surface for argument-driven and CSV-backed parity modes."""

    def __init__(self) -> None:
        """Create a composed legacy CLI instance for shared helper delegation."""
        self._base = _BaseBFS2CLI()
        # Expose subcommand groups explicitly so Fire lists them (the __getattr__
        # fallback alone keeps them out of `bfs --help`). A group is an object,
        # not a function, so the routing guard test has to look for it separately
        # from the plain commands -- `analytics` was unreachable for exactly that
        # reason while `docs/cli.md` advertised it.
        self.beaker = self._base.beaker
        self.tune = self._base.tune
        self.analytics = self._base.analytics
        self.examples = self._base.examples
        self.recipes = self._base.recipes
        self.memory = self._base.memory
        self.models = self._base.models

    def __getattr__(self, name: str) -> Any:
        """Delegate attribute access for base-CLI internals to the composed instance.

        This reaches shared helpers, not commands: Fire routes only what
        ``dir()`` reports, and a name answered here alone is absent from it.
        Every command therefore needs an explicit wrapper below.
        """
        return getattr(self._base, name)

    def batch(self, *args: Any, **kwargs: Any) -> int:
        """Run the legacy CSV batch command through the composed base CLI."""
        return self._base.batch(*args, **kwargs)

    def formats(self, *args: Any, **kwargs: Any) -> None:
        """Delegate the ``formats`` supported-format report to ``BFS2CLI``.

        Fire only exposes commands that are explicitly defined on the composed
        console class, so ``__getattr__`` alone is not enough to surface this
        command.
        """
        return self._base.formats(*args, **kwargs)

    def info(self, *args: Any, **kwargs: Any) -> None:
        """Delegate the ``info`` environment summary to ``BFS2CLI``.

        Fire only exposes commands that are explicitly defined on the composed
        console class, so ``__getattr__`` alone is not enough to surface this
        command.
        """
        return self._base.info(*args, **kwargs)

    def merge_fragments(self, *args: Any, **kwargs: Any) -> int:
        """Delegate the ``merge-fragments`` post-segmentation CLI to ``BFS2CLI``.

        Fire only exposes commands that are explicitly defined on the composed
        console class, so ``__getattr__`` alone is not enough to surface this
        command.
        """
        return self._base.merge_fragments(*args, **kwargs)

    def presets(self, *args: Any, **kwargs: Any) -> None:
        """Delegate the ``presets`` list/apply command to ``BFS2CLI``.

        Fire only exposes commands that are explicitly defined on the composed
        console class, so ``__getattr__`` alone is not enough to surface this
        command.
        """
        return self._base.presets(*args, **kwargs)

    def assistant_mcp(self, *args: Any, **kwargs: Any) -> None:
        """Delegate ``assistant_mcp`` (the assistant's tools over stdio) to ``BFS2CLI``.

        Fire only exposes commands that are explicitly defined on the composed
        console class, so ``__getattr__`` alone is not enough to surface this
        command.
        """
        return self._base.assistant_mcp(*args, **kwargs)

    # --- interactive Data Viewer (P3-10)
    def data_viewer(
        self,
        project: str = "",
        project_roots: str | Sequence[str] = "",
        workspace: str = "",
        chain: str = "",
        mode: str = "auto",
        port: int = 0,
        debug: bool = False,
    ) -> int:
        # Fire only routes commands defined on the console class, and builds `--help` from this
        # signature and docstring, so both mirror BFS2CLI.data_viewer rather than taking *args.
        return self._base.data_viewer(
            project,
            project_roots=project_roots,
            workspace=workspace,
            chain=chain,
            mode=mode,
            port=port,
            debug=debug,
        )

    data_viewer.__doc__ = _BaseBFS2CLI.data_viewer.__doc__

    # --- profiling (W6)
    def profile(self, project: str, params_csv: str = "", verbose: bool = False, **overrides: Any) -> int:
        # Fire only routes commands defined on the console class, and builds `--help` from this
        # signature and docstring, so both mirror BFS2CLI.profile rather than taking *args.
        return self._base.profile(project, params_csv=params_csv, verbose=verbose, **overrides)

    profile.__doc__ = _BaseBFS2CLI.profile.__doc__

    # --- batch-effect QC report and batch correction (P3-13)
    # Text options arrive as typed: a control label 1.50 or 0 is text in the table, and so is a qc_* cell.
    @_text_as_typed("verbose")
    def qc_report(
        self,
        project: str,
        project_roots: str | Sequence[str] = "",
        output_dir: str = "",
        params_csv: str = "",
        verbose: bool = False,
        **overrides: Any,
    ) -> int:
        # Fire only routes commands defined on the console class, and builds `--help` from this
        # signature and docstring, so both mirror BFS2CLI.qc_report rather than taking *args.
        return self._base.qc_report(
            project,
            project_roots=project_roots,
            output_dir=output_dir,
            params_csv=params_csv,
            verbose=verbose,
            **overrides,
        )

    qc_report.__doc__ = _BaseBFS2CLI.qc_report.__doc__

    @_text_as_typed("verbose")
    def batch_correct(
        self,
        project_roots: str | Sequence[str],
        method: str = "robust_z",
        group: str = "",
        exclude_columns: str | Sequence[str] = "",
        batch_column: str | Sequence[str] = "auto",
        batch_map: str = "",
        chain: str = "",
        feature_families: str | Sequence[str] = "all",
        control_column: str = "",
        control_label: str = "",
        covariates: str | Sequence[str] = "",
        reference_batch: str = "",
        predictions_name: str = "",
        workspace: str = "default",
        output_dir: str = "",
        verbose: bool = False,
    ) -> int:
        # Mirrors BFS2CLI.batch_correct for Fire's routing and --help (see qc_report above).
        return self._base.batch_correct(
            project_roots,
            method=method,
            group=group,
            exclude_columns=exclude_columns,
            batch_column=batch_column,
            batch_map=batch_map,
            chain=chain,
            feature_families=feature_families,
            control_column=control_column,
            control_label=control_label,
            covariates=covariates,
            reference_batch=reference_batch,
            predictions_name=predictions_name,
            workspace=workspace,
            output_dir=output_dir,
            verbose=verbose,
        )

    batch_correct.__doc__ = _BaseBFS2CLI.batch_correct.__doc__

    def classifier_benchmark(
        self,
        annotations: str,
        features: str,
        feature_sets: str | Sequence[str] = "gpu+cp",
        output_dir: str = "classifier_benchmark",
        gold_model: str = "",
        extra_tables: str | Sequence[str] = "",
        merge_classes: str | Sequence[str] = "",
        model_type: str = "random_forest",
        folds: int = 5,
        repeats: int = 5,
        seed: int = 0,
        n_bootstrap: int = 10000,
        train_fractions: str | float | Sequence[float] = "1.0",
    ) -> int:
        # Fire only routes commands defined on the console class, and builds `--help` from this
        # signature and docstring, so both mirror BFS2CLI.classifier_benchmark.
        return self._base.classifier_benchmark(
            annotations,
            features,
            feature_sets=feature_sets,
            output_dir=output_dir,
            gold_model=gold_model,
            extra_tables=extra_tables,
            merge_classes=merge_classes,
            model_type=model_type,
            folds=folds,
            repeats=repeats,
            seed=seed,
            n_bootstrap=n_bootstrap,
            train_fractions=train_fractions,
        )

    classifier_benchmark.__doc__ = _BaseBFS2CLI.classifier_benchmark.__doc__

    def denoise_profile(self, *args: Any, **kwargs: Any) -> int:
        """Delegate the ``denoise_profile`` cross-project normalisation CLI to ``BFS2CLI``.

        Fire only exposes commands that are explicitly defined on the composed
        console class, so ``__getattr__`` alone is not enough to surface this
        command.
        """
        return self._base.denoise_profile(*args, **kwargs)

    def profile_timing(self, *args: Any, **kwargs: Any) -> None:
        """Delegate the ``profile-timing`` timelapse interval CLI to ``BFS2CLI``.

        Fire only exposes commands that are explicitly defined on the composed
        console class, so ``__getattr__`` alone is not enough to surface this
        command.
        """
        return self._base.profile_timing(*args, **kwargs)

    def luxar_tracks(self, *args: Any, **kwargs: Any) -> None:
        """Delegate ``luxar-tracks`` (frame-indexed geff for a luxar scene) to ``BFS2CLI``.

        Fire only routes commands defined on this class; ``__getattr__`` is not enough.
        """
        return self._base.luxar_tracks(*args, **kwargs)

    def luxar_qc(self, *args: Any, **kwargs: Any) -> None:
        """Delegate ``luxar-qc`` (per-nucleus splat retention check) to ``BFS2CLI``.

        Fire only routes commands defined on this class; ``__getattr__`` is not enough.
        """
        return self._base.luxar_qc(*args, **kwargs)

    def query(self, *args: Any, **kwargs: Any) -> None:
        """Delegate the ``query`` feature-catalog SQL CLI to ``BFS2CLI``.

        Fire only exposes commands that are explicitly defined on the composed
        console class, so ``__getattr__`` alone is not enough to surface this
        command.
        """
        return self._base.query(*args, **kwargs)

    @functools.wraps(_BaseBFS2CLI.review_membranes)
    def review_membranes(self, *args: Any, **kwargs: Any) -> int:
        """Expose the membrane reviewer to Fire on the composed console."""
        return self._base.review_membranes(*args, **kwargs)

    @functools.wraps(_BaseBFS2CLI.review_tracks)
    def review_tracks(self, *args: Any, **kwargs: Any) -> int:
        """Expose the tracking-case reviewer to Fire on the composed console."""
        return self._base.review_tracks(*args, **kwargs)

    @functools.wraps(_BaseBFS2CLI.make_review_cases)
    def make_review_cases(self, *args: Any, **kwargs: Any) -> int:
        """Expose the tracking-case sheet generator to Fire on the composed console."""
        return self._base.make_review_cases(*args, **kwargs)

    def review_sheets(self, *args: Any, **kwargs: Any) -> int | None:
        """Delegate the ``review-sheets`` contact-sheet review CLI to ``BFS2CLI``.

        Fire only exposes commands that are explicitly defined on the composed
        console class, so ``__getattr__`` alone is not enough to surface this
        command.
        """
        return self._base.review_sheets(*args, **kwargs)

    # wraps: `bfs make_labelfree_project -- --help` then shows the real arguments and docstring.
    @functools.wraps(_BaseBFS2CLI.make_labelfree_project)
    def make_labelfree_project(self, *args: Any, **kwargs: Any) -> int:
        """Delegate ``make_labelfree_project`` to ``BFS2CLI`` (Fire routes only commands defined here)."""
        return self._base.make_labelfree_project(*args, **kwargs)

    # wraps: `bfs make_train_crops -- --help` then shows the real arguments and docstring.
    @functools.wraps(_BaseBFS2CLI.make_train_crops)
    def make_train_crops(self, *args: Any, **kwargs: Any) -> int:
        """Delegate ``make_train_crops`` to ``BFS2CLI`` (Fire routes only commands defined here)."""
        return self._base.make_train_crops(*args, **kwargs)

    # wraps: `bfs review_train_crops -- --help` then shows the real arguments and docstring.
    @functools.wraps(_BaseBFS2CLI.review_train_crops)
    def review_train_crops(self, *args: Any, **kwargs: Any) -> int:
        """Delegate ``review_train_crops`` to ``BFS2CLI`` (Fire routes only commands defined here)."""
        return self._base.review_train_crops(*args, **kwargs)

    # wraps: `bfs stage_train_crops -- --help` then shows the real arguments and docstring.
    @functools.wraps(_BaseBFS2CLI.stage_train_crops)
    def stage_train_crops(self, *args: Any, **kwargs: Any) -> int:
        """Delegate ``stage_train_crops`` to ``BFS2CLI`` (Fire routes only commands defined here)."""
        return self._base.stage_train_crops(*args, **kwargs)

    def service(self, *args: Any, **kwargs: Any) -> None:
        """Delegate the ``service`` REST API server command to ``BFS2CLI``.

        Fire only exposes commands that are explicitly defined on the composed
        console class, so ``__getattr__`` alone is not enough to surface this
        command.
        """
        return self._base.service(*args, **kwargs)

    def version(self, *args: Any, **kwargs: Any) -> None:
        """Delegate the ``version`` command to ``BFS2CLI``.

        Fire only exposes commands that are explicitly defined on the composed
        console class, so ``__getattr__`` alone is not enough to surface this
        command.
        """
        return self._base.version(*args, **kwargs)

    def train_labelfree(self, *args: Any, **kwargs: Any) -> int:
        """Delegate label-free model training to ``BFS2CLI``.

        Fire only surfaces commands explicitly defined on the composed console
        class, so the ``__getattr__`` fallback is not enough to expose this one.
        """
        return self._base.train_labelfree(*args, **kwargs)

    def train_labelfree_select(self, *args: Any, **kwargs: Any) -> int:
        """Delegate label-free model selection to ``BFS2CLI``.

        Fire only surfaces commands explicitly defined on the composed console
        class, so the ``__getattr__`` fallback is not enough to expose this one.
        """
        return self._base.train_labelfree_select(*args, **kwargs)

    def train(self, *args: Any, **kwargs: Any) -> int:
        """Delegate Cellpose fine-tuning to ``BFS2CLI.train``.

        Fire only dispatches commands explicitly defined on the composed console
        class, so the ``__getattr__`` fallback is not enough to surface this one.
        """
        return self._base.train(*args, **kwargs)

    def train_sweep(self, *args: Any, **kwargs: Any) -> int:
        """Delegate the learning-curve training sweep to ``BFS2CLI.train_sweep``."""
        return self._base.train_sweep(*args, **kwargs)

    def _run_batch_pipeline(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate shared pipeline execution to ``BFS2CLI``."""
        return self._base._run_batch_pipeline(*args, **kwargs)

    def _do_postprocess(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate direct postprocess execution helper to ``BFS2CLI``."""
        return self._base._do_postprocess(*args, **kwargs)

    @staticmethod
    def _parse_stages(stages: str | list[str] | tuple[str, ...]) -> list[str]:
        """Normalize comma-separated or sequence stage input."""
        if isinstance(stages, (list, tuple)):
            return [str(stage).strip() for stage in stages if str(stage).strip()]
        return [stage.strip() for stage in str(stages).split(",") if stage.strip()]

    @staticmethod
    def _normalize_output_dir(output_dir: str | Path | None) -> str:
        """Return an absolute output path unless the caller supplied one already."""
        raw = str(output_dir or "project")
        if _looks_like_absolute_path(raw):
            return raw
        return str(Path(raw).expanduser().resolve())

    @classmethod
    def _choose_output_dir(cls, params: dict[str, Any], output_dir: str | Path | None) -> str:
        """Prefer ``project_root`` when ``--output-dir`` is left as ``project``."""
        raw_output = str(output_dir or "project")
        project_root = str(params.get("project_root", "") or "").strip()
        if raw_output == "project" and project_root:
            return cls._normalize_output_dir(project_root)
        return cls._normalize_output_dir(raw_output)

    @staticmethod
    def _apply_override(params: dict[str, Any], key: str, value: Any, *, allow_empty: bool = False) -> None:
        """Apply one direct CLI override to the effective params dictionary."""
        normalized = _normalize_key(key)
        if value is None:
            return
        if isinstance(value, str):
            value = value.strip()
            if value == "" and not allow_empty:
                return
        if isinstance(value, str) and value.lower() in _BOOL_STRINGS:
            raw = value.lower()
            if raw in {"true", "yes", "on"}:
                value = True
            elif raw in {"false", "no", "off"}:
                value = False

        if normalized == "use_3d":
            params["seg_nuclei_method"] = "3d_flows" if bool(value) else "2d_stitched"
            return

        params[_canonical_key(normalized)] = _to_csv_value(value)

    @classmethod
    def _apply_channel(cls, params: dict[str, Any], channel: str | int | None, *, input_path: str = "") -> None:
        """Map a channel index or name onto the segmentation/tracking channel-index params.

        A name is resolved to its index through ``ch{i}_name`` (then the input's own
        channel names); an unknown name raises.
        """
        if channel is None or str(channel).strip() == "":
            return
        raw = str(channel).strip()
        if not _is_int_like(raw):
            raw = str(_channel_index_for_name(raw, params, input_path))
        for key in (
            "nuclei_channel_index",
            "seg_nuclei_channel_index",
            "seg_input_channel_index",
            "seg_roi_source_channel_index",
            "track_mask_channel_index",
        ):
            params[key] = raw

    @classmethod
    def _apply_common_runtime(
        cls,
        params: dict[str, Any],
        *,
        gpu: bool,
        gpu_device: int | str = 0,
        gpu_devices: str = "",
        gpu_slots_per_device: int = 1,
        gpu_auto_tune: bool = True,
    ) -> None:
        """Apply GPU/runtime settings shared across stages.

        The generic ``gpu_*`` keys only reach preprocessing; segmentation, tracking and
        feature extraction each read their own prefixed keys, so those must be set too
        or ``--gpu-devices`` / ``--gpu-slots-per-device`` silently affect nothing on
        those stages.

        Every per-stage key is set unconditionally. The only caller builds its dict from
        ``_default_params()`` rather than from a user's ``--params-csv``, so there is
        nothing to clobber, and a key left unset is a flag the user passed that quietly
        did nothing.
        """
        params["gpu_device"] = _to_csv_value(gpu_device)
        if gpu_devices:
            params["gpu_devices"] = gpu_devices
        params["gpu_slots_per_device"] = _to_csv_value(gpu_slots_per_device)
        params["gpu_auto_tune"] = _to_csv_value(gpu_auto_tune)
        for key in (
            "crop_use_gpu",
            "zatt_use_gpu",
            "denoise_use_gpu",
            "seg_gpu_roi",
            "track_use_gpu",
            # The batch engine ANDs these with its own --gpu flag, so --no-gpu already
            # forces CPU at runtime — except cp_use_gpu, which params_adapter reads with
            # no use_gpu_flag guard. Set them all anyway: --export-params writes this
            # dict to a CSV, and a CSV produced by --no-gpu must not claim GPU.
            "seg_use_gpu",
            "feature_use_gpu",
            "cp_use_gpu",
            "classify_use_gpu",
        ):
            params[key] = _to_csv_value(gpu)
        # --gpu-devices is the plural CSV string; --gpu-device is a single index. Gating
        # the per-stage keys on the plural form alone left `--gpu-device 1` running
        # segmentation on GPU 0.
        effective_devices = gpu_devices or _to_csv_value(gpu_device)
        params["track_gpu_devices"] = effective_devices
        params["seg_gpu_devices"] = effective_devices
        params["feat_gpu_device"] = effective_devices
        # params_adapter builds the request's gpu_device from the SINGULAR keys, which
        # ship as "auto"; _get_param swallows the int("auto") ValueError and hands back
        # 0, so the request still said GPU 0 under --gpu-device 1. These hold one index,
        # not the plural list, so take the first entry — and only when it is an index,
        # to avoid writing "auto" back over the registry default.
        primary_device = effective_devices.split(",")[0].strip()
        if _is_int_like(primary_device):
            params["seg_gpu_device"] = primary_device
            params["track_gpu_device"] = primary_device
        params["track_gpu_slots_per_device"] = _to_csv_value(gpu_slots_per_device)
        params["seg_gpu_slots_per_device"] = _to_csv_value(gpu_slots_per_device)
        params["feat_gpu_slots"] = _to_csv_value(gpu_slots_per_device)
        params["track_gpu_auto_tune"] = _to_csv_value(gpu_auto_tune)
        params["seg_gpu_auto_tune"] = _to_csv_value(gpu_auto_tune)
        params["feat_gpu_auto_tune"] = _to_csv_value(gpu_auto_tune)

    @staticmethod
    def _kwargs_get(kwargs: dict[str, Any], *keys: str) -> str:
        """Return the first non-empty string value for any canonical/alias key."""
        for key in keys:
            for candidate in {key, _normalize_key(key), _canonical_key(key)}:
                value = kwargs.get(candidate)
                if value not in (None, ""):
                    return str(value)
        return ""

    def _build_params_from_cli(
        self,
        *,
        input_path: str = "",
        output_dir: str = "project",
        stage: str = "pipeline",
        gpu: bool = True,
        channel: str = "",
        channels: str = "",
        gpu_device: int | str = 0,
        gpu_devices: str = "",
        gpu_slots_per_device: int = 1,
        gpu_auto_tune: bool = True,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build an effective params dictionary from direct CLI arguments."""
        params: dict[str, Any] = _default_params()
        params["project_root"] = self._normalize_output_dir(output_dir)
        params["input_mode"] = "Single Path"
        if input_path:
            params["raw"] = str(input_path)
        if stage:
            params["cli_stage"] = stage

        self._apply_common_runtime(
            params,
            gpu=gpu,
            gpu_device=gpu_device,
            gpu_devices=gpu_devices,
            gpu_slots_per_device=gpu_slots_per_device,
            gpu_auto_tune=gpu_auto_tune,
        )
        overrides = overrides or {}
        _check_nuclei_method_flags(overrides)
        # A channel name resolves through ch{i}_name, so a --ch<i>-name given on the same
        # command line must be in place first. An explicit nuclei channel replaces --channel
        # as the source of every channel-index key, so segmentation (nuclei_channel_index)
        # and tracking's mask channel agree; an explicit --track-mask-channel-index or
        # --seg-roi-source-channel-index is applied with the other overrides and still wins.
        for key, value in overrides.items():
            if re.fullmatch(r"ch\d+_name", _normalize_key(key)):
                self._apply_override(params, key, value)
        self._apply_channel(params, _explicit_nuclei_channel(overrides) or channel, input_path=input_path)
        if channels:
            params["channels_to_process"] = channels
            params["feat_channels"] = channels
            params["denoise_channels"] = channels
            params["blackref_channels"] = channels
            params["zatt_channels"] = channels

        for key, value in overrides.items():
            if _normalize_key(key) in _NUCLEI_CHANNEL_FLAGS:
                continue  # already set (a name resolved to its index) by _apply_channel above
            self._apply_override(params, key, value, allow_empty=_canonical_key(key) in _EMPTY_CLEAR_KEYS)

        # Auto-populate voxel sampling from input metadata when the user
        # didn't pass it explicitly. Cellpose anisotropy and tracking z_scale
        # depend on accurate sampling; without this, pure-CLI users hitting
        # a TIFF folder either fail loudly (if defaults are removed) or
        # silently miscalibrate.
        if input_path and not _has_voxel_sampling(params):
            try:
                from bfs2.io.metadata_extractor import extract_metadata

                meta = extract_metadata(input_path)
                if meta.voxel_size_x_um and meta.voxel_size_x_um > 0:
                    params["voxel_xy_um"] = str(meta.voxel_size_x_um)
                if meta.voxel_size_z_um and meta.voxel_size_z_um > 0:
                    params["voxel_z_um"] = str(meta.voxel_size_z_um)
                if meta.voxel_size_x_um and meta.voxel_size_z_um and meta.voxel_size_x_um > 0:
                    params["anisotropy_ratio"] = str(meta.voxel_size_z_um / meta.voxel_size_x_um)
            except Exception:
                # Surface the underlying problem via the orchestrator-level
                # resolver (which raises a richer error). Don't swallow silently
                # here — but don't fail the params build either, because some
                # CLI calls (e.g. preprocessing-only on an already-canonical
                # folder) may not need anisotropy at all.
                pass

        return params

    def _run_direct_cli(
        self,
        *,
        input_path: str,
        output_dir: str,
        stages: str | list[str] | tuple[str, ...],
        params: dict[str, Any],
        gpu: bool,
        verbose: bool,
        save_params_csv: str = "",
    ) -> int:
        """Run a CLI-built params dict through the shared batch pipeline engine."""
        if save_params_csv:
            saved = _write_params_csv(params, save_params_csv)
            print(f"Saved CLI parameters to {saved}")

        result = self._run_batch_pipeline(
            input_path=input_path,
            output_dir=self._choose_output_dir(params, output_dir),
            stages=self._parse_stages(stages),
            params=params,
            gpu=gpu,
            verbose=verbose,
        )
        if isinstance(result, dict):
            return 0 if result.get("success", False) else 1
        return 0 if bool(result) else 1

    def _run_from_params_csv(
        self,
        *,
        params_csv: str,
        stages: str | list[str] | tuple[str, ...],
        input_path: str = "",
        output_dir: str = "project",
        dataset_csv: str = "",
        gpu: bool = True,
        verbose: bool = False,
    ) -> int:
        """Run one or more stages using an existing GUI-saved params CSV."""
        params_csv_path = str(Path(params_csv).expanduser())
        stage_list = self._parse_stages(stages)
        stage_arg = ",".join(stage_list)

        params = load_params_csv(params_csv_path)
        params["_config_csv_path"] = params_csv_path

        explicit_dataset_csv = str(dataset_csv or "").strip()
        saved_dataset_csv = str(params.get("file_list_csv", "") or params.get("csv_filepath", "") or "").strip()
        saved_raw = str(params.get("raw", "") or "").strip()
        input_mode = str(params.get("input_mode", "") or "").strip().lower()

        dataset_for_batch = explicit_dataset_csv
        if not dataset_for_batch and not input_path:
            dataset_for_batch = saved_dataset_csv
            if not dataset_for_batch and input_mode == "csv file of paths" and saved_raw.lower().endswith(".csv"):
                dataset_for_batch = saved_raw

        if dataset_for_batch:
            return self.batch(
                params_csv=params_csv_path,
                dataset_csv=dataset_for_batch,
                stages=stage_arg,
                output_dir=self._choose_output_dir(params, output_dir),
                gpu=gpu,
                verbose=verbose,
            )

        if input_path:
            if str(input_path).strip() != saved_raw:
                _refresh_file_derived_voxels(params, str(input_path))
            params["raw"] = str(input_path)
            params["input_mode"] = "Single Path"

        input_for_run = str(input_path or params.get("raw", "") or "").strip()
        if not input_for_run:
            print("Error: no input file was supplied and params_csv does not contain a raw path")
            return 1
        if input_for_run.lower().endswith(".csv"):
            print("Error: input resolves to a CSV file; pass it as --dataset-csv for batch parity")
            return 1

        return self._run_direct_cli(
            input_path=input_for_run,
            output_dir=self._choose_output_dir(params, output_dir),
            stages=stage_list,
            params=params,
            gpu=gpu,
            verbose=verbose,
        )

    def preprocess(
        self,
        input_path: str = "",
        output_dir: str = "project",
        channels: str = "",
        denoise: bool = True,
        black_reference: bool = True,
        z_attenuation: bool = True,
        gpu: bool = True,
        gpu_device: int = 0,
        gpu_devices: str = "",
        gpu_slots_per_device: int = 1,
        gpu_auto_tune: bool = True,
        params_csv: str = "",
        dataset_csv: str = "",
        save_params_csv: str = "",
        verbose: bool = False,
        **kwargs: Any,
    ) -> int:
        """Run preprocessing from either a params CSV or direct CLI arguments."""
        input_path = input_path or self._kwargs_get(kwargs, "raw", "input_path")
        channels = channels or self._kwargs_get(kwargs, "channels_to_process", "channels")
        if params_csv:
            return self._run_from_params_csv(
                params_csv=params_csv,
                dataset_csv=dataset_csv,
                input_path=input_path,
                output_dir=output_dir,
                stages="preprocess",
                gpu=gpu,
                verbose=verbose,
            )
        if not input_path:
            print("Error: input_path or --raw is required unless --params-csv is supplied")
            return 1
        overrides = {
            "channels_to_process": channels,
            "denoise_enabled": denoise,
            "blackref_enabled": black_reference,
            "zatt_enabled": z_attenuation,
            **kwargs,
        }
        params = self._build_params_from_cli(
            input_path=input_path,
            output_dir=output_dir,
            stage="preprocess",
            gpu=gpu,
            channels=channels,
            gpu_device=gpu_device,
            gpu_devices=gpu_devices,
            gpu_slots_per_device=gpu_slots_per_device,
            gpu_auto_tune=gpu_auto_tune,
            overrides=overrides,
        )
        return self._run_direct_cli(
            input_path=input_path,
            output_dir=output_dir,
            stages="preprocess",
            params=params,
            gpu=gpu,
            verbose=verbose,
            save_params_csv=save_params_csv,
        )

    def segment(
        self,
        input_path: str = "",
        channel: str = "",
        output_dir: str = "project",
        model: str = "cpsam",
        diameter: float | None = None,
        flow_threshold: float = 0.0,
        cellprob_threshold: float = 0.0,
        min_size: int = 100,
        gpu: bool = True,
        gpu_device: int = 0,
        gpu_devices: str = "",
        gpu_slots_per_device: int = 1,
        gpu_auto_tune: bool = True,
        use_3d: bool | None = None,
        params_csv: str = "",
        dataset_csv: str = "",
        save_params_csv: str = "",
        verbose: bool = False,
        **kwargs: Any,
    ) -> int:
        """Run segmentation from either a params CSV or direct CLI arguments."""
        input_path = input_path or self._kwargs_get(kwargs, "raw", "input_path", "seg_input_path")
        # Preserve `channel == 0` (a valid Fire-coerced channel index) by checking
        # for explicit empty-string / None instead of falsy. The bare `or` would
        # replace int 0 with the kwargs fallback because `0 or x` evaluates to x.
        if channel is None or (isinstance(channel, str) and channel == ""):
            channel = self._kwargs_get(
                kwargs,
                "seg_nuclei_channel_index",
                "seg_input_channel_index",
                "nuclei_channel_index",
            )
        # Escape hatch (#8b): when both --input_path and --params_csv are supplied AND
        # the input path is already a canonical-layout TIFF directory (either a single
        # scene dir or a parent containing scene subdirs), skip the rigid
        # _run_from_params_csv input-source resolver and use the path as-is.
        if params_csv and input_path and Path(input_path).is_dir() and any(Path(input_path).rglob("*_C*_T*.tif")):
            params = load_params_csv(str(Path(params_csv).expanduser()))
            return self._run_direct_cli(
                input_path=input_path,
                output_dir=output_dir,
                stages="segment",
                params=params,
                gpu=gpu,
                verbose=verbose,
            )
        if params_csv:
            return self._run_from_params_csv(
                params_csv=params_csv,
                dataset_csv=dataset_csv,
                input_path=input_path,
                output_dir=output_dir,
                stages="segment",
                gpu=gpu,
                verbose=verbose,
            )
        if not input_path:
            print("Error: input_path or --raw is required unless --params-csv is supplied")
            return 1
        # Guard (#8c): Fire coerces digit-only strings (--channel "0") to int 0;
        # `if not channel:` would then mistake a valid channel-0 selection for an empty value.
        if channel is None or str(channel).strip() == "":
            print("Error: channel or a canonical channel-index flag is required unless --params-csv is supplied")
            return 1
        overrides = {
            "seg_model_nuc": model,
            "use_3d": use_3d,
            "diameter": diameter,
            "flow_threshold": flow_threshold,
            "cellprob_threshold": cellprob_threshold,
            "min_size": min_size,
            "seg_run_nuclei": True,
            **kwargs,
        }
        params = self._build_params_from_cli(
            input_path=input_path,
            output_dir=output_dir,
            stage="segment",
            gpu=gpu,
            channel=channel,
            gpu_device=gpu_device,
            gpu_devices=gpu_devices,
            gpu_slots_per_device=gpu_slots_per_device,
            gpu_auto_tune=gpu_auto_tune,
            overrides=overrides,
        )
        params["seg_flow_threshold"] = _to_csv_value(flow_threshold)
        params["flow_threshold"] = _to_csv_value(flow_threshold)
        params["seg_cellprob_threshold"] = _to_csv_value(cellprob_threshold)
        params["cellprob_threshold"] = _to_csv_value(cellprob_threshold)
        if diameter is not None:
            params["seg_diameter"] = _to_csv_value(diameter)
            params["diameter"] = _to_csv_value(diameter)
        params["seg_min_object_volume"] = _to_csv_value(min_size)
        # Direct-mode param injection (#8d): cli.py reads seg_nuclei_* names; cli_parity
        # was only setting the unprefixed variants, so direct mode tripped cli.py:1866
        # ("Headless mode now requires explicit CSV values") despite defaults being set
        # on the function signature.
        params["seg_nuclei_flow_threshold"] = _to_csv_value(flow_threshold)
        params["seg_nuclei_cellprob_threshold"] = _to_csv_value(cellprob_threshold)
        params["seg_nuclei_min_size"] = _to_csv_value(min_size)
        params["seg_nuclei_stitch_threshold"] = _to_csv_value(0.0)
        return self._run_direct_cli(
            input_path=input_path,
            output_dir=output_dir,
            stages="segment",
            params=params,
            gpu=gpu,
            verbose=verbose,
            save_params_csv=save_params_csv,
        )

    def features(
        self,
        masks_dir: str = "",
        raw_dir: str = "",
        channels: str = "",
        output_dir: str = "project",
        measurements: str = "intensity,shape,texture",
        gpu: bool = True,
        output_format: str = "parquet",
        params_csv: str = "",
        dataset_csv: str = "",
        save_params_csv: str = "",
        verbose: bool = False,
        **kwargs: Any,
    ) -> int:
        """Extract features from either CSV-backed or direct CLI arguments."""
        masks_dir = masks_dir or self._kwargs_get(kwargs, "track_masks_folder", "feat_masks_dir", "masks_dir")
        raw_dir = raw_dir or self._kwargs_get(kwargs, "feat_raw_dir", "raw_dir", "raw")
        channels = channels or self._kwargs_get(kwargs, "feat_channels", "channels_to_process", "channels")
        if params_csv:
            return self._run_from_params_csv(
                params_csv=params_csv,
                dataset_csv=dataset_csv,
                output_dir=output_dir,
                stages="features",
                gpu=gpu,
                verbose=verbose,
            )
        if not masks_dir or not raw_dir or not channels:
            print("Error: masks_dir, raw_dir, and channels are required unless --params-csv is supplied")
            return 1
        input_path = raw_dir or masks_dir or output_dir
        overrides = {
            "track_masks_folder": masks_dir,
            "feat_masks_dir": masks_dir,
            "feat_raw_dir": raw_dir,
            "feat_channels": channels,
            "feature_output_format": output_format,
            "feat_measurements": measurements,
            **kwargs,
        }
        params = self._build_params_from_cli(
            input_path=input_path,
            output_dir=output_dir,
            stage="features",
            gpu=gpu,
            channels=channels,
            overrides=overrides,
        )
        return self._run_direct_cli(
            input_path=input_path,
            output_dir=output_dir,
            stages="features",
            params=params,
            gpu=gpu,
            verbose=verbose,
            save_params_csv=save_params_csv,
        )

    def classify(
        self,
        features_path: str = "",
        output_dir: str = "project",
        model_path: str | None = None,
        annotations_path: str | None = None,
        classifier_type: str = "random_forest",
        gpu: bool = True,
        params_csv: str = "",
        dataset_csv: str = "",
        save_params_csv: str = "",
        verbose: bool = False,
        **kwargs: Any,
    ) -> int:
        """Classify features from either CSV-backed or direct CLI arguments."""
        features_path = features_path or self._kwargs_get(kwargs, "cls_features_file", "features_path")
        if params_csv:
            return self._run_from_params_csv(
                params_csv=params_csv,
                dataset_csv=dataset_csv,
                output_dir=output_dir,
                stages="classify",
                gpu=gpu,
                verbose=verbose,
            )
        if not features_path:
            print("Error: features_path is required unless --params-csv is supplied")
            return 1
        # Validate what the stage will hand the trainer; --cls-model-type outranks --classifier-type.
        _resolve_classifier_type(self._kwargs_get(kwargs, "cls_model_type") or classifier_type)
        overrides = {
            "cls_features_file": features_path,
            "cls_model_file": model_path or "",
            "cls_annotations_file": annotations_path or "",
            "cls_model_type": classifier_type,
            **kwargs,
        }
        params = self._build_params_from_cli(
            input_path=features_path,
            output_dir=output_dir,
            stage="classify",
            gpu=gpu,
            overrides=overrides,
        )
        return self._run_direct_cli(
            input_path=features_path,
            output_dir=output_dir,
            stages="classify",
            params=params,
            gpu=gpu,
            verbose=verbose,
            save_params_csv=save_params_csv,
        )

    def track(
        self,
        masks_dir: str = "",
        output_dir: str = "project",
        channel: str = "",
        search_radius: str | float = "auto",
        gap_frames: int = 2,
        min_track_length: int = 1,
        gpu: bool = True,
        gpu_device: int = 0,
        gpu_devices: str = "",
        gpu_slots_per_device: int = 1,
        gpu_auto_tune: bool = True,
        params_csv: str = "",
        dataset_csv: str = "",
        save_params_csv: str = "",
        verbose: bool = False,
        **kwargs: Any,
    ) -> int:
        """Track masks from either CSV-backed or direct CLI arguments."""
        masks_dir = masks_dir or self._kwargs_get(kwargs, "track_masks_folder", "masks_dir")
        channel = channel or self._kwargs_get(kwargs, "track_mask_channel_index", "channel")
        if params_csv:
            return self._run_from_params_csv(
                params_csv=params_csv,
                dataset_csv=dataset_csv,
                output_dir=output_dir,
                stages="track",
                gpu=gpu,
                verbose=verbose,
            )
        if not masks_dir:
            print("Error: masks_dir or --track-masks-folder is required unless --params-csv is supplied")
            return 1
        overrides = {
            "track_masks_folder": masks_dir,
            "track_search_radius": search_radius,
            "track_gap_frames": gap_frames,
            "track_min_length": min_track_length,
            **kwargs,
        }
        params = self._build_params_from_cli(
            input_path=masks_dir,
            output_dir=output_dir,
            stage="track",
            gpu=gpu,
            channel=channel,
            gpu_device=gpu_device,
            gpu_devices=gpu_devices,
            gpu_slots_per_device=gpu_slots_per_device,
            gpu_auto_tune=gpu_auto_tune,
            overrides=overrides,
        )
        return self._run_direct_cli(
            input_path=masks_dir,
            output_dir=output_dir,
            stages="track",
            params=params,
            gpu=gpu,
            verbose=verbose,
            save_params_csv=save_params_csv,
        )

    def pipeline(
        self,
        input_path: str = "",
        output_dir: str = "project",
        stages: str = "preprocess,segment,features,track",
        channel: str = "",
        channels: str = "",
        model: str = "cpsam",
        use_3d: bool | None = None,
        gpu: bool = True,
        gpu_device: int = 0,
        gpu_devices: str = "",
        gpu_slots_per_device: int = 1,
        gpu_auto_tune: bool = True,
        params_csv: str = "",
        dataset_csv: str = "",
        save_params_csv: str = "",
        verbose: bool = False,
        **kwargs: Any,
    ) -> int:
        """Run the multi-stage pipeline from CSV or direct CLI arguments."""
        input_path = input_path or self._kwargs_get(kwargs, "raw", "input_path")
        channel = channel or self._kwargs_get(
            kwargs,
            "seg_nuclei_channel_index",
            "seg_input_channel_index",
            "nuclei_channel_index",
        )
        channels = channels or self._kwargs_get(kwargs, "feat_channels", "channels_to_process", "channels")
        if params_csv:
            return self._run_from_params_csv(
                params_csv=params_csv,
                dataset_csv=dataset_csv,
                input_path=input_path,
                output_dir=output_dir,
                stages=stages,
                gpu=gpu,
                verbose=verbose,
            )
        if not input_path:
            print("Error: input_path or --raw is required unless --params-csv is supplied")
            return 1
        overrides = {
            "seg_model_nuc": model,
            "use_3d": use_3d,
            **kwargs,
        }
        params = self._build_params_from_cli(
            input_path=input_path,
            output_dir=output_dir,
            stage="pipeline",
            gpu=gpu,
            channel=channel,
            channels=channels,
            gpu_device=gpu_device,
            gpu_devices=gpu_devices,
            gpu_slots_per_device=gpu_slots_per_device,
            gpu_auto_tune=gpu_auto_tune,
            overrides=overrides,
        )
        return self._run_direct_cli(
            input_path=input_path,
            output_dir=output_dir,
            stages=stages,
            params=params,
            gpu=gpu,
            verbose=verbose,
            save_params_csv=save_params_csv,
        )


def main() -> None:
    """Run the parity CLI surface directly."""
    fire.Fire(CSVParityBFS2CLI)


if __name__ == "__main__":
    main()
