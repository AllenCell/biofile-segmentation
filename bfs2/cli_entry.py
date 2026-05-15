"""Final BFS2 console entrypoint with argument-driven and CSV-backed parity."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import fire

from bfs2.api import load_params_csv
from bfs2.cli_parity import CSVParityBFS2CLI as _CSVParityBFS2CLI
from bfs2.cli_parity import _default_param_rows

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

        has_channel = bool(str(kwargs.get("channel", "") or "").strip())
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

    def postprocess(
        self,
        project_dir: str = "",
        output_dir_name: str = "ZarrOut",
        xy_chunk: int = 1024,
        z_chunk: int = 64,
        clevel: int = 1,
        threads: int = 8,
        workers: int = 4,
        zarr_format: int = 2,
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

        overrides = {
            "pp_enabled": True,
            "pp_output_dir": output_dir_name,
            "pp_xy_chunk": xy_chunk,
            "pp_z_chunk": z_chunk,
            "pp_clevel": clevel,
            "pp_threads": threads,
            "pp_workers": workers,
            "pp_zarr_format": zarr_format,
            "pp_network_path": network_base,
            "pp_copy_workers": copy_workers,
            "pp_enable_sharding": enable_sharding,
            "pp_shard_z_blocks": shard_z_blocks if shard_z_blocks is not None else "",
            "pp_overwrite": overwrite,
            "pp_manifest_format": manifest_format,
            "pp_manifest_name": manifest_name,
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


def main() -> None:
    """Run the BFS2 console."""
    fire.Fire(BFS2Console)


if __name__ == "__main__":
    main()
