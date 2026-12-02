"""Final BFS2 console entrypoint with argument-driven and CSV-backed parity."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Any

import fire

from bfs2.api import load_params_csv
from bfs2.cli_parity import CSVParityBFS2CLI as _CSVParityBFS2CLI
from bfs2.cli_parity import _default_param_rows, _explicit_nuclei_channel
from bfs2.config.parameter_schema import CropParameters
from bfs2.config.stages import DEFAULT_BATCH_STAGES
from bfs2.io.filelist_generator import (
    generate_filelist_from_paths_csv,
    generate_filelist_from_single_path,
)
from bfs2.io.scene_resolver import SceneSelectionError

_RUNTIME_KEYS_TO_CLEAR = (
    "scene",
    "tp_range",
    "file_list_csv",
    "csv_filepath",
    "debug_params_csv_path",
    "debug_filelist_csv_path",
    "br_path",
    "crop_z_min",
    "crop_z_max",
    "crop_y_min",
    "crop_y_max",
    "crop_x_min",
    "crop_x_max",
    "nuclei_channel_index",
    "nuclei_channel_index_secondary",
    "cyto_channel_index",
    "bf_channel_index",
    "seg_nuclei_channel_index",
    "seg_cyto_channel_index",
    "seg_structure_channel_index",
    "seg_roi_source_channel_index",
    "seg_input_channel_index",
    "track_mask_channel_index",
)


def _normalized_override_keys(overrides: dict[str, Any]) -> set[str]:
    """Return direct and dash-normalized keys explicitly supplied by CLI."""
    keys: set[str] = set()
    for key in overrides:
        raw = str(key).strip()
        keys.add(raw)
        keys.add(raw.replace("-", "_"))
    return keys


class BFS2Console(_CSVParityBFS2CLI):
    """Public BFS2 console command surface."""

    def _build_params_from_cli(self, **kwargs: Any) -> dict[str, Any]:
        """Build params from direct CLI args without inheriting sample runtime paths.

        The packaged example ``processing_parameters.csv`` is useful as a schema
        seed, but it can contain demonstration paths, scene selections, channel
        indices, and short time ranges. Direct CLI mode must not inherit those
        runtime values. Explicit CLI overrides are preserved.
        """
        params = super()._build_params_from_cli(**kwargs)
        overrides = kwargs.get("overrides") or {}
        explicit = _normalized_override_keys(overrides if isinstance(overrides, dict) else {})
        explicit.update(_normalized_override_keys({k: v for k, v in kwargs.items() if v not in (None, "")}))

        # An explicit --nuclei-channel-index sets the channel-derived keys just as --channel does.
        has_channel = bool(str(kwargs.get("channel", "") or "").strip()) or bool(
            _explicit_nuclei_channel(overrides if isinstance(overrides, dict) else {})
        )
        for key in _RUNTIME_KEYS_TO_CLEAR:
            if key in explicit:
                continue
            # Channel-derived keys are valid when the caller supplied --channel.
            if has_channel and key in {
                "nuclei_channel_index",
                "seg_nuclei_channel_index",
                "seg_input_channel_index",
                "seg_roi_source_channel_index",
                "track_mask_channel_index",
            }:
                continue
            params[key] = ""

        params["input_mode"] = "Single Path"
        input_path = str(kwargs.get("input_path", "") or "").strip()
        output_dir = str(kwargs.get("output_dir", "project") or "project").strip()
        if input_path:
            params["raw"] = input_path
        if output_dir:
            params["project_root"] = self._normalize_output_dir(output_dir)
        return params

    def params(self, stage: str = "", search: str = "", format: str = "table") -> int:
        """List every canonical processing parameter callable from direct CLI.

        Examples:
            bfs params
            bfs params --stage segment
            bfs params --search cellpose
            bfs params --stage track --format csv
        """
        rows = _default_param_rows()
        stage_filter = str(stage or "").strip().lower()
        search_filter = str(search or "").strip().lower()

        filtered: list[dict[str, str]] = []
        for row in rows:
            row_stage = str(row.get("Stage", "") or "")
            row_key = str(row.get("Parameter", "") or "")
            row_desc = str(row.get("Description", "") or "")
            if stage_filter and row_stage.lower() != stage_filter:
                continue
            if search_filter and search_filter not in f"{row_key} {row_stage} {row_desc}".lower():
                continue
            filtered.append(row)

        if not filtered:
            print("No matching BFS2 parameters found.")
            return 1

        fmt = str(format or "table").strip().lower()
        if fmt == "csv":
            writer = csv.DictWriter(sys.stdout, fieldnames=["Parameter", "Value", "Stage", "Description"])
            writer.writeheader()
            for row in filtered:
                writer.writerow({key: row.get(key, "") for key in writer.fieldnames})
            return 0

        current_stage = None
        for row in filtered:
            row_stage = row.get("Stage", "") or "unknown"
            if row_stage != current_stage:
                current_stage = row_stage
                print(f"\n[{current_stage}]")
            key = row.get("Parameter", "")
            default = row.get("Value", "")
            desc = row.get("Description", "")
            print(f"  --{key.replace('_', '-')}  ({key})")
            if default not in (None, ""):
                print(f"      default: {default}")
            if desc:
                print(f"      {desc}")
        return 0

    def parameters(self, stage: str = "", search: str = "", format: str = "table") -> int:
        """Alias for `bfs params`."""
        return self.params(stage=stage, search=search, format=format)

    def classify_multi(
        self,
        projects: str = "",
        manifest: str = "",
        output: str = "",
        batch_normalize: str = "auto",
        threshold: float = 0.05,
        measure_only: bool = False,
        cv_folds: int = 5,
    ) -> int:
        """Train one classifier pooled across several project roots.

        Runs the staged plan in order: prerequisite checks, assembly, the
        leave-one-plate-out measurement, then per-batch normalisation only if
        that measurement says it is needed.

        --measure-only reports the measurement and discards the model rather
        than saving it. A model IS fitted, because the leave-one-plate-out
        numbers describe a real model; it is simply not written to disk. This
        is the cheap way to answer "can these plates be pooled at all?".

        Examples:
            bfs classify_multi --measure-only --projects "C:/proj/3500008816,C:/proj/3500008817"
            bfs classify_multi --projects "C:/a,C:/b" --output C:/models/pooled.pkl
            bfs classify_multi --manifest C:/models/pooled_manifest.json --batch-normalize true
        """
        from bfs2.classification.multi_project import (
            manifest_from_projects,
            run_multi_project_training,
            summarize_run,
        )
        from bfs2.classification.training_manifest import TrainingManifest

        if not projects and not manifest:
            print("Provide --projects (comma-separated roots) or --manifest (a saved manifest JSON).")
            return 1

        try:
            if manifest:
                training_manifest = TrainingManifest.load(manifest)
            else:
                roots = [p.strip() for p in str(projects).split(",") if p.strip()]
                training_manifest = manifest_from_projects(roots)
            print(f"Pooling {len(training_manifest.sources)} project(s): {', '.join(training_manifest.dataset_ids)}")

            normalize: str | bool = str(batch_normalize).strip().lower()
            if normalize in ("true", "yes", "on", "1"):
                normalize = True
            elif normalize in ("false", "no", "off", "0"):
                normalize = False
            elif normalize != "auto":
                print(f"--batch-normalize must be auto, true or false; got {batch_normalize!r}")
                return 1

            result = run_multi_project_training(
                training_manifest,
                batch_normalize=normalize,
                batch_effect_threshold=float(threshold),
                cv_folds=int(cv_folds),
                measure=True,
            )
        except (ValueError, FileNotFoundError) as exc:
            print(f"Error: {exc}")
            return 1

        for line in summarize_run(result):
            print(line)

        # A prerequisite problem is a data-configuration mismatch that no
        # amount of pooling or normalisation fixes, so it is a non-zero exit
        # even though a model was produced — the model is not trustworthy and
        # a script should not treat the run as clean.
        if result["prerequisites"]["problems"]:
            print("\nRefusing to report success: the prerequisite problems above are confounds, not warnings.")
            return 2

        if measure_only:
            print("\n--measure-only: a model was trained for the validation above but not saved.")
            return 0

        if not output:
            print("\nNo --output given; the trained model was not saved.")
            return 0

        from pathlib import Path as _Path

        out_path = _Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # trainer.save(), not a hand-rolled joblib dict: prediction goes
        # through BatchClassifier.from_model_file -> ClassifierTrainer.load,
        # which needs model_type, model_params and feature_names. A bundle
        # missing those loads as nothing usable, and a pooled model that
        # cannot predict is not a feature.
        result["trainer"].save(out_path)
        manifest_path = out_path.with_name(f"{out_path.stem}_manifest.json")
        training_manifest.save(manifest_path)
        print(f"\nSaved model to {out_path}")
        print(f"Saved manifest to {manifest_path}")
        return 0

    def tools_path(self, platform: str = "") -> int:
        """Print where the numbered workflow wrappers (.bat/.sh) live in this install.

        The installer copies them into <install>/BFS/scripts for double-clicking; this locates the
        packaged originals, which is what a plain `pip install bfs2` gets.

        Examples:
            bfs tools-path
            bfs tools-path --platform windows
        """
        from bfs2.tools import wrappers_dir

        want = str(platform or "").strip().lower() or ("windows" if sys.platform.startswith("win") else "linux")
        if want not in ("windows", "linux"):
            print(f"error: --platform must be 'windows' or 'linux', got {want!r}.", file=sys.stderr)
            return 2
        path = wrappers_dir(want)
        if not path.is_dir():
            print(f"error: packaged wrappers not found at {path}.", file=sys.stderr)
            return 1
        print(path)
        return 0

    def align(
        self,
        project_root: str = "",
        barcodes: str = "all",
        align_channels: str = "auto",
        ref_channel: str = "",
        ref_camera_channels: str = "",
        transform: str = "affine",
        beads: str = "",
        check_all_beads: bool = False,
        no_qc: bool = False,
        force_qc: bool = False,
        qc_dir: str = "",
        min_distance: int = 5,
        threshold_rel: float = 0.2,
        dry_run: bool = False,
        output: str = "",
    ) -> int:
        """Bead camera/channel alignment: fit, record, QC and apply per project.

        Splits each dataset's channels into the reference camera (never warped, since those
        channels are co-registered by construction) and everything else, fits a transform mapping
        each remaining channel onto the reference, then applies it to the denoised TIFFs and crops
        every preprocessing output to the common valid FOV so they all share dims.

        Channel names come from image metadata, so no naming convention is assumed — set
        --ref-camera-channels / --ref-channel when the built-in role table doesn't recognize them.
        The bead image and the dataset must use matching channel names.

        Examples:
            bfs align --project-root /data/plates
            bfs align --project-root /data/plates --barcodes 3500008771 --dry-run
            bfs align --project-root /data/plates --ref-camera-channels "Trans,Far Red" \
                --ref-channel "Far Red"
            bfs align --project-root /data/plates --transform translation --no-qc
        """
        from bfs2.preprocessing.alignment_run import align_projects

        if not str(project_root or "").strip():
            print("error: --project-root is required.", file=sys.stderr)
            return 2
        try:
            result = align_projects(
                project_root,
                barcodes=barcodes,
                align_channels=align_channels,
                ref_channel=ref_channel,
                ref_camera_channels=ref_camera_channels,
                transform=transform,
                beads=beads,
                check_all_beads=check_all_beads,
                qc=not no_qc,
                force_qc=force_qc,
                qc_dir=qc_dir,
                min_distance=min_distance,
                threshold_rel=threshold_rel,
                dry_run=dry_run,
                output=output,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        def _metric(row: dict[str, Any], key: str) -> str:
            """A channel skipped by skip_missing_channels carries no metric, so `:.3f` on the
            missing/None value would raise AFTER the alignment already wrote its artifacts —
            the user got a traceback instead of the report path.

            bool is excluded because it is an int subclass (True would print "1.000"), and
            non-finite floats because a failed fit yields nan/inf, which reads as a real value.
            """
            value = row.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                return f"{value:.3f}"
            return "n/a"

        for proj in result["projects"]:
            for row in proj["rows"]:
                print(
                    f"  {proj['barcode']} {row['channel']}->{row['reference']}: "
                    f"{row['n_beads']} beads, residual {_metric(row, 'pre_median_um')}"
                    f"->{_metric(row, 'post_median_um')} um, "
                    f"NCC {_metric(row, 'ncc_pre')}->{_metric(row, 'ncc_post')}"
                )
            if proj["qc_written"]:
                print(f"  {proj['barcode']} QC -> {proj['qc_dir']}")
        for name, err in result["failed"]:
            print(f"  {name}: skipped ({err})", file=sys.stderr)
        report_path = result.get("report_path")
        if report_path:
            print(
                f"\nWrote {report_path}. Per barcode: configs/channel_alignment.json "
                f"(applied by the pipeline), configs/channel_alignment.csv (readable record), "
                f"configs/bead_qc/ (QC)."
            )
        else:
            print("\nNo alignment report written (no barcode produced rows).")
        # Non-zero on ANY failed barcode: a cron/CI job gating on the exit code has no other way to
        # see that 1 of 50 was skipped, and the wrappers' `if errorlevel 1` message says exactly that.
        return 1 if result["failed"] else 0

    def postprocess(
        self,
        project_dir: str = "",
        output_dir_name: str = "ZarrOut",
        xy_chunk: int = 1024,
        z_chunk: int = 8,
        clevel: int = 1,
        threads: int = 8,
        workers: int = 4,
        zarr_format: int | None = None,
        network_base: str = "",
        copy_workers: int = 8,
        enable_sharding: bool = False,
        shard_z_blocks: int | None = None,
        overwrite: bool = False,
        manifest_format: str = "yaml",
        manifest_name: str = "",
        params_csv: str = "",
        dataset_csv: str = "",
        save_params_csv: str = "",
        gpu: bool = True,
        verbose: bool = False,
        **kwargs: Any,
    ) -> int:
        """Run OME-Zarr/manifest postprocessing.

        With ``--params-csv``, use the same batch/headless engine as
        ``bfs batch``. Without ``--params-csv``, build a params dict from CLI
        arguments and route through the same pipeline engine used by batch.

        Parameters mirror the legacy ``BFS2CLI.postprocess`` signature where
        applicable, including ``enable_sharding`` and ``shard_z_blocks``.
        Extra CSV/argument-driven controls are handled as optional extensions.
        """
        if params_csv:
            params = load_params_csv(str(Path(params_csv).expanduser()))
            effective_project = project_dir or str(params.get("project_root", "") or "project")
            return self._run_from_params_csv(
                params_csv=params_csv,
                dataset_csv=dataset_csv,
                input_path=effective_project,
                output_dir=effective_project,
                stages="postprocess",
                gpu=gpu,
                verbose=verbose,
            )

        if not project_dir:
            print("Error: project_dir is required unless --params-csv is supplied")
            return 1

        # These MUST be the post_* keys the postprocess stage actually reads
        # (bfs2/cli.py). The old pp_* spelling is registered nowhere and read by
        # nothing, so every flag on this command was silently discarded and the run
        # used CSV defaults instead.
        overrides = {
            "post_output_dir_name": output_dir_name,
            "post_xy_chunk": xy_chunk,
            "post_z_chunk": z_chunk,
            "post_clevel": clevel,
            "post_threads": threads,
            "post_workers": workers,
            "post_zarr_format": zarr_format,
            "post_network_base": network_base,
            "post_copy_workers": copy_workers,
            "post_sharding_enabled": enable_sharding,
            "post_shard_z_blocks": shard_z_blocks if shard_z_blocks is not None else "",
            "post_overwrite": overwrite,
            "post_manifest_format": manifest_format,
            "post_manifest_name": manifest_name,
            **kwargs,
        }
        params = self._build_params_from_cli(
            input_path=project_dir,
            output_dir=project_dir,
            stage="postprocess",
            gpu=gpu,
            overrides=overrides,
        )
        return self._run_direct_cli(
            input_path=project_dir,
            output_dir=project_dir,
            stages="postprocess",
            params=params,
            gpu=gpu,
            verbose=verbose,
            save_params_csv=save_params_csv,
        )

    def run(
        self,
        path: str = "",
        paths_csv: str = "",
        selected: str = "",
        br_path: str = "",
        params_csv: str = "",
        output_dir: str = "project",
        stages: str = DEFAULT_BATCH_STAGES,
        crop: bool | None = None,
        crop_percentage: int | None = None,
        crop_xy_only: bool | None = None,
        crop_roi_channel: int | None = None,
        tp_start: int | None = None,
        tp_end: int | None = None,
        channels: str = "all",
        dry_run: bool = False,
        gpu: bool = True,
        verbose: bool = False,
    ) -> int:
        """Headless filelist+pipeline entrypoint.

        Provide exactly one of:
            --path PATH        Single multi-scene CZI/ND2 file.
            --paths-csv PATH   Skeleton CSV listing one or more files in
                               the ``path`` column. Other columns optional;
                               anything missing is filled in.

        Auto-generates a fully-populated filelist CSV (one row per scene per
        file, with 3D bounding-box crop coords when crop is enabled), saves it
        under ``<output_dir>/paths_csv/file_list_<timestamp>.csv``, and then
        invokes the existing batch pipeline on a filtered copy that contains
        only the selected scenes.

        ``--selected`` accepts comma-separated scene names or 0-based indices,
        e.g. ``--selected "0,2"`` or ``--selected "D9_1,E10_1"``. When omitted,
        every scene of every file is selected.

        Crop computation honors ``crop_enabled`` from the params CSV; pass
        ``--crop`` or ``--nocrop`` to override. Pre-computed crop coords in a
        skeleton CSV row are used as-is and short-circuit recomputation for
        that file.

        Examples:
            bfs run --path movie.czi --selected "0,2" \\
                    --params-csv params.csv --output-dir out/
            bfs run --paths-csv skeleton.csv --params-csv params.csv \\
                    --output-dir out/ --crop
            bfs run --path movie.czi --params-csv params.csv --dry-run
        """
        path_str = (path or "").strip()
        paths_csv_str = (paths_csv or "").strip()

        if bool(path_str) == bool(paths_csv_str):
            print("Error: Provide exactly one of --path or --paths-csv.")
            return 1

        params_csv_str = (params_csv or "").strip()
        if not params_csv_str:
            print("Error: --params-csv is required.")
            return 1

        params_csv_path = Path(params_csv_str).expanduser()
        if not params_csv_path.exists():
            print(f"Error: Parameters file not found: {params_csv_path}")
            return 1

        if path_str and not Path(path_str).exists() and "://" not in path_str:
            print(f"Error: Input file not found: {path_str}")
            return 1
        if paths_csv_str and not Path(paths_csv_str).exists():
            print(f"Error: Skeleton CSV not found: {paths_csv_str}")
            return 1

        # Migrate before loading so legacy params files yield the same crop
        # behavior here that downstream `batch()` will see (it migrates too).
        from .config.params_io import migrate_params_csv

        migrate_params_csv(params_csv_path)
        params = load_params_csv(str(params_csv_path))
        crop_params = self._build_crop_params(
            params,
            crop=crop,
            crop_percentage=crop_percentage,
            crop_xy_only=crop_xy_only,
            crop_roi_channel=crop_roi_channel,
        )

        selected_arg = selected.strip() if selected else None
        br_arg = br_path.strip() if br_path else None

        try:
            if path_str:
                result = generate_filelist_from_single_path(
                    path=path_str,
                    output_dir=output_dir,
                    selected=selected_arg,
                    br_path=br_arg,
                    crop_params=crop_params,
                    tp_start=tp_start,
                    tp_end=tp_end,
                    channels=channels,
                )
            else:
                result = generate_filelist_from_paths_csv(
                    paths_csv=paths_csv_str,
                    output_dir=output_dir,
                    selected=selected_arg,
                    br_path=br_arg,
                    crop_params=crop_params,
                    tp_start=tp_start,
                    tp_end=tp_end,
                    channels=channels,
                )
        except SceneSelectionError as exc:
            print(f"Error: {exc}")
            return 1
        except FileNotFoundError as exc:
            print(f"Error: {exc}")
            return 1
        except ValueError as exc:
            print(f"Error: {exc}")
            return 1

        print()
        print(f"  Filelist written: {result.csv_path}")
        print(f"  Files: {result.n_input_files}")
        print(f"  Total scenes: {result.n_total_scenes}")
        print(f"  Selected: {result.n_selected_scenes}")
        print(f"  Crop computed: {result.n_crop_computed}")
        if result.n_crop_failed:
            print(f"  Crop failures: {result.n_crop_failed}")
            for file_path, scene_idx, msg in result.crop_errors:
                print(f"    [{Path(file_path).name} S{scene_idx}] {msg}")

        if result.n_selected_scenes == 0:
            print("Error: No scenes selected; nothing to run.")
            return 1

        # Always write the filtered CSV so DAG/cluster workflows can consume the
        # exact batch input artifact, even when --dry-run skips pipeline execution.
        filtered_df = result.dataframe.loc[result.dataframe["selected"]].reset_index(drop=True)
        filtered_csv_path = result.csv_path.with_name(result.csv_path.stem + "__filtered" + result.csv_path.suffix)
        filtered_df.to_csv(filtered_csv_path, index=False)
        print(f"  Filtered CSV (selected only): {filtered_csv_path}")

        if dry_run:
            print("\nDry run complete; pipeline NOT executed.")
            return 0

        return self.batch(
            params_csv=str(params_csv_path),
            dataset_csv=str(filtered_csv_path),
            stages=stages,
            output_dir=output_dir,
            gpu=gpu,
            verbose=verbose,
        )

    def _build_crop_params(
        self,
        params: dict[str, Any],
        *,
        crop: bool | None,
        crop_percentage: int | None,
        crop_xy_only: bool | None,
        crop_roi_channel: int | None,
    ) -> CropParameters:
        """Compose ``CropParameters`` from the params CSV with CLI overrides applied."""
        from .config.parameter_schema import CropParameters

        def _truthy(value: Any, fallback: bool) -> bool:
            if value is None:
                return fallback
            if isinstance(value, bool):
                return value
            return str(value).strip().lower() in ("true", "1", "yes", "t", "y")

        def _int_or_default(value: Any, fallback: int) -> int:
            if value is None or value == "":
                return fallback
            try:
                return int(float(value))
            except (TypeError, ValueError):
                return fallback

        defaults = CropParameters()
        crop_enabled_param = _truthy(params.get("crop_enabled"), defaults.crop_enabled)
        crop_enabled = crop if crop is not None else crop_enabled_param

        return CropParameters(
            crop_enabled=crop_enabled,
            crop_percentage=(
                crop_percentage
                if crop_percentage is not None
                else _int_or_default(params.get("crop_percentage"), defaults.crop_percentage)
            ),
            crop_xy_only=(
                crop_xy_only if crop_xy_only is not None else _truthy(params.get("crop_xy_only"), defaults.crop_xy_only)
            ),
            crop_use_gpu=_truthy(params.get("crop_use_gpu"), defaults.crop_use_gpu),
            crop_roi_channel=(
                crop_roi_channel
                if crop_roi_channel is not None
                else _int_or_default(params.get("crop_roi_channel"), defaults.crop_roi_channel)
            ),
            crop_min_component_pct=float(
                params.get("crop_min_component_pct", defaults.crop_min_component_pct) or defaults.crop_min_component_pct
            ),
            crop_threshold_mode=str(
                params.get("crop_threshold_mode", defaults.crop_threshold_mode) or defaults.crop_threshold_mode
            ),
            crop_threshold_percentile=float(
                params.get("crop_threshold_percentile", defaults.crop_threshold_percentile)
                or defaults.crop_threshold_percentile
            ),
            crop_threshold_manual=float(
                params.get("crop_threshold_manual", defaults.crop_threshold_manual) or defaults.crop_threshold_manual
            ),
            crop_use_specific_timepoint=_truthy(
                params.get("crop_use_specific_timepoint"),
                defaults.crop_use_specific_timepoint,
            ),
            crop_timepoint=_int_or_default(params.get("crop_timepoint"), defaults.crop_timepoint),
        )


def main() -> None:
    """Run the BFS2 console.

    Fire returns a command's return value but never turns it into a process exit
    status, so a command that reports failure by returning a non-zero int would
    still exit 0. Propagate it, so wrappers that gate on the exit code (the
    tuner, the Windows .bat installers, CI jobs, the process-datasets watcher)
    can tell a failed run from a successful one.
    """
    rc = fire.Fire(BFS2Console)
    # bool is a subclass of int: a command returning True must not exit 1.
    if isinstance(rc, int) and not isinstance(rc, bool) and rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
