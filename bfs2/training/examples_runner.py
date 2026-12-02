"""Execute and verify the bounded, CPU-only training examples through the CLI."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from bfs2.training.examples import (
    CLASSIFICATION_RECIPES,
    TRACKING_RECIPES,
    TRAINING_RECIPES,
    TrainingExamplesRequest,
    TrainingExamplesResult,
    _write_csv,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_inputs(project: Path, recipe: str) -> dict[str, Any]:
    """Require the untouched generated inputs, including host-resolved CSVs."""
    manifest = json.loads((project / "example.json").read_text(encoding="utf-8"))
    _require(
        manifest.get("origin") == "generated_synthetic" and manifest.get("recipe") == recipe,
        "This command only runs generated BFS examples; prepare a fresh example project.",
    )
    _require(manifest.get("schema_version") == 1 and bool(manifest.get("files")), "Invalid example manifest.")
    for item in manifest["files"]:
        path = (project / item["path"]).resolve()
        _require(path.is_relative_to(project), f"Example asset escapes project: {item['path']}")
        _require(path.is_file(), f"Missing example asset: {path}")
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], f"Example asset changed: {path}")
    from bfs2.config.params_io import load_params_csv

    config = load_params_csv(project / "configs" / "processing_parameters.csv")
    _require(
        Path(config["project_root"]).resolve() == project, "Project moved; generate a fresh pack at its destination."
    )
    return manifest


def _cli(project: Path, label: str, args: list[str], report: dict[str, Any]) -> None:
    """Use the current BFS interpreter, propagate failures and retain the exact log."""
    logs = project / "dry_run"
    logs.mkdir(exist_ok=True)
    log = logs / f"{label}.log"
    command = [sys.executable, "-m", "bfs2.cli_entry", *args]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg", PYTHONUTF8="1")
    started = time.monotonic()
    step: dict[str, Any] = {"step": label, "command": command, "log": str(log.relative_to(project)), "status": "failed"}
    report["steps"].append(step)
    with log.open("w", encoding="utf-8") as handle:
        try:
            completed = subprocess.run(
                command, stdout=handle, stderr=subprocess.STDOUT, env=environment, timeout=180, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{label} exceeded 180 seconds; see {log}") from exc
    step["seconds"] = round(time.monotonic() - started, 3)
    step["exit_code"] = completed.returncode
    _require(completed.returncode == 0, f"{label} failed with exit {completed.returncode}; see {log}")
    step["status"] = "passed"


def _batch(project: Path, stages: str, report: dict[str, Any], config: Path | None = None) -> None:
    _cli(
        project,
        stages.replace(",", "-"),
        [
            "batch",
            str(config or project / "configs" / "processing_parameters.csv"),
            str(project / "paths_csv" / "file_list.csv"),
            "--output-dir",
            str(project),
            "--stages",
            stages,
            "--gpu=False",
            "--force=True",
        ],
        report,
    )


def _verify_features(project: Path, manifest: dict[str, Any], report: dict[str, Any]) -> Any:
    import pandas as pd
    import tifffile

    from bfs2.utils.xp import get_array_module

    xp = get_array_module("numpy")
    features = pd.read_csv(project / "features" / "Raw_features.csv")
    expected = pd.read_csv(project / "reference" / "annotations.csv")
    keys = ["scene_id", "timepoint", "object_id"]
    _require(not features.duplicated(keys).any(), "Duplicate feature identities.")
    _require(
        set(features[keys].itertuples(index=False, name=None))
        == set(expected[keys].itertuples(index=False, name=None)),
        "Feature rows do not match the reference scene/timepoint/object identities.",
    )
    raw = project / "preprocessed" / "Raw"
    expected_count = manifest["source_volumes"] * manifest["shape_tczyx"][0] * 4
    _require(len(list(raw.rglob("*.tif"))) == expected_count, "Unexpected number of extracted channel volumes.")
    source_images = {}
    for scene in features.scene_id.unique():
        stem = scene.removesuffix("_S0")
        source_images[scene] = tifffile.imread(project / "input" / stem / f"{stem}.tif").reshape(
            manifest["shape_tczyx"]
        )
    for (scene, frame), group in features.groupby(["scene_id", "timepoint"]):
        mask = tifffile.imread(project / "reference_masks" / "nuclei" / scene / f"{scene}_C0_T{frame:04d}_cp_masks.tif")
        for channel in range(4):
            image = tifffile.imread(raw / scene / f"{scene}_C{channel}_T{frame:04d}.tif")
            _require(image.shape == mask.shape == (24, 64, 64), "Extracted axes or mask alignment changed.")
            _require(
                bool(xp.array_equal(image, source_images[scene][frame - 1, channel])),
                "Preprocessing changed source pixels or TCZYX ordering.",
            )
            for _, row in group.iterrows():
                values = image[mask == int(row.object_id)]
                suffix = f"_C{channel}_nuclei_Raw"
                _require(
                    bool(xp.isclose(row[f"gpu_int_mean{suffix}"], values.mean(), atol=0.01)),
                    "Measured channel intensity differs from the source voxels.",
                )
                _require(
                    bool(xp.isclose(row[f"gpu_volume_um3{suffix}"], len(values) * 0.25)),
                    "Measured volume does not match reference voxels × calibrated voxel volume.",
                )
    report["checks"].append(
        f"{len(features)} feature rows: exact object identities, all four channel means and physical volumes"
    )
    return features


def _verify_tracking(project: Path, report: dict[str, Any]) -> None:
    import pandas as pd

    tables = list((project / "tracked").rglob("object_id_to_track_id.csv"))
    _require(len(tables) == 1, "Expected one tracking lookup table.")
    tracks = pd.read_csv(tables[0])
    _require(len(tracks) == 20 and tracks.track_id.nunique() == 4, "Expected four tracks and twenty observations.")
    _require(not tracks.duplicated(["object_id", "timepoint"]).any(), "Duplicate tracking observations.")
    _require(tracks.groupby("object_id").track_id.nunique().eq(1).all(), "An example object changed track identity.")
    _require(tracks.groupby("track_id").timepoint.nunique().eq(5).all(), "A track is missing a frame.")
    report["checks"].append("Four continuous tracks, five frames each, no identity switches")


def _verify_classification(project: Path, report: dict[str, Any]) -> None:
    import pandas as pd

    predictions = pd.read_csv(project / "classification" / "predictions.csv")
    expected = pd.read_csv(project / "reference" / "annotations.csv")
    joined = expected.merge(predictions, on=["scene_id", "timepoint", "object_id"], validate="one_to_one")
    _require(len(joined) == len(expected) == len(predictions), "Classification dropped reference objects.")
    _require(
        joined["class"].eq(joined.predicted_class).all(), "Classifier did not recover the synthetic marker classes."
    )
    report["checks"].append(
        f"Classifier fitted and predicted {len(joined)} synthetic examples with both marker classes recovered"
    )
    report["not_run"].append(
        "Held-out biological or mitotic classifier accuracy; these predictions reuse the teaching set"
    )


def _sorting_inputs(project: Path, features: Any, report: dict[str, Any]) -> Path:
    """Select the nuclear-channel coordinates explicitly for the generic plugin."""
    from bfs2.tuning.runner import derive_params_csv

    columns = {f"gpu_centroid_{axis}_um_C0_nuclei_Raw": f"gpu_centroid_{axis}_um" for axis in "zyx"}
    selected = features[["scene_id", "timepoint", "object_id", *columns]].rename(columns=columns)
    destination = project / "dry_run" / "sorting_centroids.csv"
    selected.to_csv(destination, index=False)
    report["checks"].append("Sorting input selects C0 nuclear centroids in micrometers, preserving object identities")
    return derive_params_csv(
        project / "configs" / "processing_parameters.csv",
        {
            "plugin_cell_sorting_kinetics_features_file": str(destination),
            "plugin_cell_sorting_kinetics_classification_file": str(project / "classification" / "predictions.csv"),
        },
        project / "configs" / "sorting_parameters.csv",
    )


def _verify_plugin(project: Path, recipe: str, report: dict[str, Any]) -> None:
    import pandas as pd

    if recipe == "zeiss-20x-labelfree-epithelium":
        table = pd.read_csv(project / "plugin_output" / "epithelium_thickness" / "tables" / "epithelium_thickness.csv")
        _require(
            len(table) == 1 and bool(table["thickness_mean_um"].eq(8).all()), "The sheet should measure 8 µm thick."
        )
        _require(bool(table["measured_columns"].eq(2304).all()), "Expected 48 × 48 measured sheet columns.")
        report["checks"].append("Axial sheet thickness: 8 µm across 2,304 columns")
    elif recipe == "seg-cell-sorting-plugin":
        tables = list((project / "plugin_output" / "cell_sorting_kinetics").rglob("*.csv"))
        _require(len(tables) == 1, "Expected one sorting results CSV.")
        table = pd.read_csv(tables[0])
        _require(len(table) == 5 and table.n_cells_total.eq(4).all(), "Expected five sorting frames with four cells.")
        _require(
            table.coordinate_units.eq("um").all() and table.n_edges.gt(0).all(),
            "Sorting must use physical coordinates and nonempty neighborhoods.",
        )
        _require(table.n_cells_A.eq(2).all() and table.n_cells_B.eq(2).all(), "Expected two cells of each class.")
        report["checks"].append(
            "Five sorting frames: two cells per class, physical coordinates, nonempty neighbor graphs"
        )
    else:
        import tifffile

        from bfs2.utils.xp import get_array_module

        xp = get_array_module("numpy")
        table = pd.read_csv(project / "plugin_output" / "spheroid_thickness" / "tables" / "spheroid_metrics_all.csv")
        mask = tifffile.imread(next((project / "reference_masks" / "cell").rglob("*.tif")))
        _require(len(table) == 1, "Expected one connected spheroid shell.")
        row = table.iloc[0]
        _require(
            bool(xp.isclose(row.shell_volume_um3, xp.count_nonzero(mask) * 0.25)),
            "Spheroid shell volume differs from reference voxels.",
        )
        _require(
            2.5 < row.thickness_mean_um < 4.5 and row.lumen_volume_um3 > 0,
            "Expected a closed lumen and approximately 3.5 µm shell wall.",
        )
        _require(
            bool(xp.isclose(row.shell_volume_um3 + row.lumen_volume_um3, row.solid_volume_um3)),
            "Shell and lumen volumes do not sum to the enclosing volume.",
        )
        report["checks"].append(
            "One closed spheroid: exact shell voxel volume, positive lumen, wall thickness within one Z voxel of 3.5 µm"
        )


def _verify_export(project: Path, report: dict[str, Any]) -> None:
    import tifffile
    import zarr

    from bfs2.utils.xp import get_array_module

    xp = get_array_module("numpy")
    stores = list((project / "ZarrOut" / "preprocessed" / "Raw").rglob("example_00_S0.zarr"))
    _require(len(stores) == 1, "Expected exactly one exported Raw image store.")
    group = zarr.open_group(stores[0], mode="r")
    array = group["0"]
    if not isinstance(array, zarr.Array):
        raise ValueError("OME-Zarr level 0 is not an image array.")
    _require(array.shape == (1, 4, 24, 64, 64), "OME-Zarr export changed TCZYX dimensions.")
    for channel in range(4):
        original = tifffile.imread(
            project / "preprocessed" / "Raw" / "example_00_S0" / f"example_00_S0_C{channel}_T0001.tif"
        )
        _require(bool(xp.array_equal(array[0, channel], original)), "OME-Zarr intensity values changed during export.")
    metadata: Any = group.attrs.asdict()
    scale = metadata["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"]
    _require(scale[-3:] == [1.0, 0.5, 0.5], "OME-Zarr lost physical ZYX calibration.")
    _require(bool(list((project / "manifests").glob("*.yaml"))), "Postprocessing did not produce a project manifest.")
    report["checks"].append(
        "OME-Zarr reopened: all four channels byte-exact, TCZYX dimensions and ZYX calibration retained; project manifests written"
    )


def _training_preflight(project: Path, recipe: str, report: dict[str, Any]) -> None:
    import pandas as pd

    compartment = "nuclei" if recipe.endswith("nuclei") else "cell"
    _cli(
        project,
        "training-preflight",
        [
            "train_labelfree",
            "--project-dirs",
            str(project),
            "--init",
            "scratch",
            "--compartment",
            compartment,
            "--fl-source",
            "raw",
            "--output-dir",
            str(project),
            "--model-name",
            "example_preflight",
            "--dry-run=True",
            "--gpu=False",
            "--cnr-gate=False",
            "--seg-eval=False",
            "--roi-size",
            "16,32,32",
            "--holdout-stems",
            "example_03",
        ],
        report,
    )
    training = project / "training" / "example_preflight"
    table = pd.read_csv(training / "training_set.csv")
    _require(
        len(table) == 3 and not table.stem.str.contains("example_03").any(),
        "Training split must exclude the held-out fourth volume.",
    )
    for field, channel in (("input_path", 2), ("target_path", 0 if compartment == "nuclei" else 1)):
        _require(
            table[field].map(lambda value, channel=channel: Path(value).is_file() and f"_C{channel}_" in value).all(),
            "Training pairs use missing files or wrong channels.",
        )
    _require((training / "recipe.md").is_file(), "Training preflight did not export its reproducible recipe.")
    _require(not list(training.glob("*.ckpt")), "Unexpected model checkpoint in a staging-only run.")
    report["checks"].append(
        f"Label-free {compartment}: three training pairs, fourth volume excluded, C2 input and C{0 if compartment == 'nuclei' else 1} target"
    )
    report["not_run"].append(
        "Label-free weight loading and model fitting; --init scratch avoids a checkpoint download during staging"
    )


def _grid_preflight(project: Path, report: dict[str, Any]) -> None:
    from bfs2.config.params_io import load_params_csv
    from bfs2.tuning.grid import expand_grid, parse_grid_spec
    from bfs2.tuning.runner import derive_params_csv

    spec = "seg_nuclei_min_size=30,60,100;seg_nuclei_cellprob_threshold=-1,0,1"
    combinations = expand_grid(parse_grid_spec(spec))
    rows = []
    for index, combo in enumerate(combinations):
        config = derive_params_csv(
            project / "configs" / "processing_parameters.csv", combo, project / "tuning" / f"candidate_{index:02d}.csv"
        )
        loaded = load_params_csv(config)
        _require(all(loaded[key] == value for key, value in combo.items()), "Tuning candidate values were lost.")
        rows.append(
            {
                "candidate": index,
                **combo,
                "parameters_csv": str(config),
                "status": "configuration_validated",
                "score": "",
            }
        )
    _write_csv(project / "tuning" / "candidates.csv", rows)
    report["checks"].append("Nine distinct segmentation candidate CSVs parsed and round-tripped")
    report["not_run"].append("Segmentation grid execution and ranking; candidate scores intentionally remain empty")


def dry_run_training_examples(request: TrainingExamplesRequest) -> TrainingExamplesResult:
    """Run real CPU stages, verify reference outputs and report omitted neural work."""
    reports = []
    result = TrainingExamplesResult(True)
    for recipe in request.recipes:
        project = request.output_dir / recipe
        report: dict[str, Any] = {
            "recipe": recipe,
            "status": "failed",
            "steps": [],
            "checks": [],
            "not_run": [
                "Neural segmentation and label-free inference",
                "Real-acquisition accuracy and microscope-specific corrections",
            ],
        }
        started = time.monotonic()
        print(f"Checking {recipe} ...", flush=True)
        try:
            manifest = _validate_inputs(project, recipe)
            _batch(project, "preprocess,features", report)
            features = _verify_features(project, manifest, report)
            if recipe in TRACKING_RECIPES:
                _batch(project, "track", report)
                _verify_tracking(project, report)
            if recipe in CLASSIFICATION_RECIPES:
                _batch(project, "classify", report)
                _verify_classification(project, report)
            if recipe in {
                "zeiss-20x-labelfree-epithelium",
                "seg-cell-sorting-plugin",
                "3d-spheroid-thickness-pipeline",
            }:
                config = _sorting_inputs(project, features, report) if recipe == "seg-cell-sorting-plugin" else None
                _batch(project, "plugins", report, config)
                _verify_plugin(project, recipe, report)
            if recipe == "3d-spheroid-thickness-pipeline":
                _batch(project, "postprocess", report)
                _verify_export(project, report)
            if recipe in TRAINING_RECIPES:
                _training_preflight(project, recipe, report)
            if recipe == "tune-grid-search":
                _grid_preflight(project, report)
            report["status"] = "passed"
            result.projects.append(project)
        except Exception as exc:  # noqa: BLE001 - keep checking independent recipes and report every failure
            report["error"] = str(exc)
            result.success = False
            result.errors.append(f"{recipe}: {exc}")
        report["seconds"] = round(time.monotonic() - started, 3)
        reports.append(report)
        print(f"  {report['status']}: {report.get('error', '; '.join(report['checks']))}", flush=True)
    request.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = request.output_dir / f"dry_run_{request.recipe}.json"
    # newline="\n": write_text defaults to newline=None, which rewrites \n to \r\n
    # on Windows. The report is generated text like the pack files, so it follows
    # the repository's LF-only contract even though it is not checksummed.
    report_path.write_text(
        json.dumps({"schema_version": 1, "success": result.success, "recipes": reports}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    summary = [
        {
            "recipe": item["recipe"],
            "status": item["status"],
            "seconds": item["seconds"],
            "checks": "; ".join(item["checks"]),
            "not_run": "; ".join(item["not_run"]),
            "error": item.get("error", ""),
        }
        for item in reports
    ]
    _write_csv(report_path.with_suffix(".csv"), summary)
    result.report_path = report_path
    return result
