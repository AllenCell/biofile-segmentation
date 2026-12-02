"""Portable, deterministic sample projects for the ten training recipes.

The generated microscopy-like volumes and reference masks are synthetic. CPU
follow-along runs exercise real BFS stages; neural inference/training is listed
separately as not executed. No private acquisitions or pretrained weights are
copied into the sample projects.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import migrate_params_csv, save_params_csv, serialize_mask_sets

EXAMPLE_RECIPES = (
    "40x-spinning-disk-seg-track",
    "mitotic-classification",
    "zeiss-20x-labelfree-epithelium",
    "labelfree-finetune-nuclei",
    "labelfree-finetune-cell",
    "lls-seg-track",
    "fixed-cell-immunostain",
    "seg-cell-sorting-plugin",
    "3d-spheroid-thickness-pipeline",
    "tune-grid-search",
)
TRACKING_RECIPES = {"40x-spinning-disk-seg-track", "mitotic-classification", "lls-seg-track"}
CLASSIFICATION_RECIPES = {"mitotic-classification", "seg-cell-sorting-plugin"}
TRAINING_RECIPES = {"labelfree-finetune-nuclei", "labelfree-finetune-cell"}
CHANNEL_NAMES = ["nuclei", "cell", "brightfield", "marker"]


@dataclass
class TrainingExamplesRequest:
    output_dir: Path
    recipe: str = "all"

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir).expanduser().resolve()
        if self.recipe != "all" and self.recipe not in EXAMPLE_RECIPES:
            raise ValueError(f"Unknown recipe {self.recipe!r}; choose all or one of {EXAMPLE_RECIPES}")

    @property
    def recipes(self) -> tuple[str, ...]:
        return EXAMPLE_RECIPES if self.recipe == "all" else (self.recipe,)


@dataclass
class TrainingExamplesResult:
    success: bool
    projects: list[Path] = field(default_factory=list)
    report_path: Path | None = None
    errors: list[str] = field(default_factory=list)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _example_volume(kind: str, frame: int, seed: int) -> tuple[Any, Any, Any]:
    """Return CZYX signal and two ZYX reference compartments on a known grid."""
    from bfs2.utils.xp import get_array_module

    xp = get_array_module("numpy")
    shape = (24, 64, 64)
    z, y, x = xp.ogrid[: shape[0], : shape[1], : shape[2]]
    nuclei = xp.zeros(shape, dtype=xp.uint16)
    cells = xp.zeros(shape, dtype=xp.uint16)
    if kind == "spheroid":
        radius = xp.sqrt(((z - 12) * 2) ** 2 + (y - 32) ** 2 + (x - 32) ** 2)
        shell = (radius >= 12) & (radius <= 19)
        sectors = 1 + (x >= 32) + 2 * (y >= 32) + 4 * (z >= 12)
        cells[shell] = xp.broadcast_to(sectors, shape)[shell]
    elif kind == "sheet":
        sheet = (z >= 7) & (z < 15) & (y >= 8) & (y < 56) & (x >= 8) & (x < 56)
        sectors = 1 + (x >= 32) + 2 * (y >= 32)
        cells[sheet] = xp.broadcast_to(sectors, shape)[sheet]
    for label, (cy, cx) in enumerate(((18, 18), (18, 44), (44, 18), (44, 44)), start=1):
        dx = frame if kind == "live" else seed % 3 - 1
        dy = frame if kind == "live" and label % 2 else 0
        distance = ((z - 11) * 2) ** 2 + (y - cy - dy) ** 2 + (x - cx - dx) ** 2
        nuclei[distance <= 5**2] = label
        if kind not in ("spheroid", "sheet"):
            cells[distance <= 8**2] = label
    rng = xp.random.default_rng(seed + frame)
    noise = rng.integers(0, 16, size=(4, *shape), dtype=xp.uint16)
    signals = noise + 100
    signals[0] += (nuclei > 0).astype(xp.uint16) * 1800
    signals[1] += (cells > 0).astype(xp.uint16) * 1200
    # This is a schematic transmitted-light-like input, not a microscope model.
    signals[2] += (cells > 0).astype(xp.uint16) * 500 + (nuclei > 0).astype(xp.uint16) * 200
    signals[3] += xp.where((nuclei > 0) & (nuclei % 2 == 0), 2400, 0).astype(xp.uint16)
    return signals, nuclei, cells


def _write_project(project: Path, recipe: str) -> dict[str, Any]:
    import tifffile

    from bfs2.utils.xp import get_array_module

    xp = get_array_module("numpy")

    is_training = recipe in TRAINING_RECIPES
    kind = "sheet" if recipe == "zeiss-20x-labelfree-epithelium" else "cells"
    if recipe == "3d-spheroid-thickness-pipeline":
        kind = "spheroid"
    if recipe in TRACKING_RECIPES | CLASSIFICATION_RECIPES:
        kind = "live"
    timepoints = 5 if kind == "live" else 1
    volumes = 4 if is_training else 1
    reference_nuclei = project / "reference_masks" / "nuclei"
    reference_cells = project / "reference_masks" / "cell"
    file_rows: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    assets: list[Path] = []
    for scene in range(volumes):
        stem = f"example_{scene:02d}"
        images = []
        for frame in range(timepoints):
            signals, nuclei, cells = _example_volume(kind, frame, seed=42 + scene)
            images.append(signals)
            for compartment, mask, channel in ((reference_nuclei, nuclei, 0), (reference_cells, cells, 1)):
                path = compartment / f"{stem}_S0" / f"{stem}_S0_C{channel}_T{frame + 1:04d}_cp_masks.tif"
                path.parent.mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(path, mask, photometric="minisblack", compression="deflate", metadata={"axes": "ZYX"})
                assets.append(path)
            for label in range(1, 5):
                annotations.append(
                    {
                        "scene_id": f"{stem}_S0",
                        "object_id": label,
                        "timepoint": frame + 1,
                        "class": "type_B" if label % 2 == 0 else "type_A",
                    }
                )
        path = project / "input" / stem / f"{stem}.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(
            path,
            xp.stack(images),
            ome=True,
            photometric="minisblack",
            compression="deflate",
            metadata={
                "axes": "TCZYX",
                "UUID": str(uuid.uuid5(uuid.NAMESPACE_URL, f"bfs-example-v1/{recipe}/{scene}")),
                "PhysicalSizeX": 0.5,
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": 0.5,
                "PhysicalSizeYUnit": "µm",
                "PhysicalSizeZ": 1.0,
                "PhysicalSizeZUnit": "µm",
                "TimeIncrement": 60.0,
                "TimeIncrementUnit": "s",
                "Channel": {"Name": CHANNEL_NAMES},
            },
        )
        assets.append(path)
        file_rows.append(
            {
                "path": str(path),
                "scene_index": 0,
                "selected": True,
                "tp_start": 1,
                "tp_end": timepoints,
                "channels": "0,1,2,3",
            }
        )
    filelist = project / "paths_csv" / "file_list.csv"
    _write_csv(filelist, file_rows)
    annotation_path = project / "reference" / "annotations.csv"
    _write_csv(annotation_path, annotations)
    assets.append(annotation_path)
    overrides: dict[str, Any] = {
        "project_root": str(project),
        "raw": str(file_rows[0]["path"]),
        "input_mode": "CSV File of Paths",
        "file_list_csv": str(filelist),
        "channel_count": 4,
        "channels_to_process": "0,1,2,3",
        "nuclei_channel_index": 0,
        "cyto_channel_index": 1,
        "bf_channel_index": 2,
        "voxel_xy_um": 0.5,
        "voxel_z_um": 1.0,
        "frame_interval_min": 1.0,
        "anisotropy_ratio": 2.0,
        "save_raw": True,
        "crop_enabled": False,
        "blackref_enabled": False,
        "zatt_enabled": False,
        "denoise_enabled": False,
        "label_free_enabled": False,
        "seg_nuclei_input_source": "Raw (no preprocessing)",
        "seg_cell_input_source": "Raw (no preprocessing)",
        "seg_run_nuclei": True,
        "seg_run_cyto": recipe in TRAINING_RECIPES or kind in ("sheet", "spheroid"),
        "seg_model_nuc": "cpsam",
        "seg_model_cyto": "cpsam",
        "seg_nuclei_method": "3d_flows",
        "seg_cell_method": "3d_flows",
        "seg_downsample": 1,
        "seg_nuclei_min_size": 30,
        "seg_nuclei_cellprob_threshold": 0.0,
        "seg_cell_min_size": 60,
        "seg_use_gpu": False,
        "seg_use_denoised": False,
        "feat_input_source": "preprocessed/Raw",
        "feat_mask_sets": serialize_mask_sets([(str(reference_nuclei), "*_cp_masks.tif", "nuclei")]),
        "feat_all_channels": True,
        "feat_normalize_channel": False,
        "feat_cp_enabled": False,
        "feat_io_workers": 1,
        "feat_compute_workers": 1,
        "feat_gpu_auto_tune": False,
        "feature_use_gpu": False,
        "feature_output_format": "csv",
        "feat_skip_if_exists": False,
        "track_masks_folder": str(reference_nuclei),
        "track_method": "overlap",
        "track_use_gpu": False,
        "track_search_radius": 8.0,
        "track_gap_frames": 1,
        "track_min_length": 1,
        "track_allow_division": False,
        "track_min_volume_um3": 0,
        "track_export_geff": False,
        "track_skip_existing": False,
        "track_workers": 1,
        "cls_model_type": "random_forest",
        "cls_custom_classes": "type_A,type_B",
        "cls_cv_folds": 2,
        "cls_annotations_file": str(annotation_path),
        "classify_use_gpu": False,
        "plugin_selected": "",
        "post_network_base": "",
        "post_workers": 1,
        "post_threads": 1,
        "post_compression_backend": "blosc",
        "post_zarr_format": 2,
        "post_include_image_folders": False,
        "post_include_mask_folders": False,
        "post_selected_tiff_targets": "preprocessed/Raw|reference_masks/cell|reference_masks/nuclei",
        "post_overwrite": True,
    }
    overrides.update({f"ch{i}_name": name for i, name in enumerate(CHANNEL_NAMES)})
    if kind == "sheet":
        overrides.update(
            plugin_selected="Epithelium Thickness",
            plugin_epithelium_thickness_labels_path=str(reference_cells / "example_00_S0"),
            plugin_epithelium_thickness_voxel_xy_um=0.5,
            plugin_epithelium_thickness_voxel_z_um=1.0,
        )
    elif kind == "spheroid":
        overrides.update(
            plugin_selected="Spheroid Thickness Metrics",
            post_selected_tiff_targets="preprocessed/Raw|reference_masks/cell|reference_masks/nuclei|plugin_output/spheroid_thickness/labels",
            plugin_spheroid_thickness_metrics_labels_path=str(reference_cells),
            plugin_spheroid_thickness_metrics_spacing="1.0,0.5,0.5",
            plugin_spheroid_thickness_metrics_use_gpu=False,
            plugin_spheroid_thickness_metrics_min_colony_volume_um3=0,
            plugin_spheroid_thickness_metrics_workers=1,
            plugin_spheroid_thickness_metrics_classify_cells_by_interface=False,
            plugin_spheroid_thickness_metrics_measure_compartment_intensity=False,
            plugin_spheroid_thickness_metrics_theta_bins=19,
            plugin_spheroid_thickness_metrics_phi_bins=36,
        )
    elif recipe == "seg-cell-sorting-plugin":
        overrides.update(
            plugin_selected="Cell Sorting Kinetics",
            plugin_cell_sorting_kinetics_class_a="type_A",
            plugin_cell_sorting_kinetics_class_b="type_B",
            plugin_cell_sorting_kinetics_neighbor_distance=15.0,
            plugin_cell_sorting_kinetics_min_probability=0.0,
            plugin_cell_sorting_kinetics_n_permutations=20,
            plugin_cell_sorting_kinetics_use_gpu=False,
            plugin_cell_sorting_kinetics_output_mode="CSV Only",
        )
    rows = [{**row, "Value": str(overrides.pop(row["Parameter"], row["Value"]))} for row in DEFAULT_PARAMS]
    rows.extend(
        {
            "Parameter": key,
            "Value": str(value),
            "Stage": "plugins" if key.startswith("plugin_") else "io",
            "Description": "Generated training example",
        }
        for key, value in overrides.items()
    )
    config = project / "configs" / "processing_parameters.csv"
    config.parent.mkdir(parents=True, exist_ok=True)
    save_params_csv(config, rows)
    # Use the same canonical ordering/channel descriptions that batch imports.
    migrate_params_csv(config)
    _write_readme(project, recipe)
    manifest = {
        "schema_version": 1,
        "recipe": recipe,
        "origin": "generated_synthetic",
        "kind": kind,
        "seed": 42,
        "shape_tczyx": [timepoints, 4, 24, 64, 64],
        "source_volumes": volumes,
        "voxel_xy_um": 0.5,
        "voxel_z_um": 1.0,
        "time_interval_seconds": 60.0,
        "reference_objects_per_frame": 4,
        "files": [
            {
                "path": str(path.relative_to(project)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
            }
            for path in [*assets, filelist, config]
        ],
        "not_validated": [
            "microscope-specific model accuracy",
            "neural segmentation",
            "label-free inference",
            "model fitting for label-free recipes",
        ],
    }
    # newline="\n": write_text defaults to newline=None, which rewrites \n to
    # \r\n on Windows -- breaking the repo's LF-only contract and making the
    # generated pack bytes host-dependent.
    (project / "example.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def _write_readme(project: Path, recipe: str) -> None:
    text = f'''# BFS example: {recipe}

These small, generated synthetic volumes teach file handling and workflow checks.
They contain four channels: 0 nuclei, 1 cell/tissue, 2 schematic brightfield,
3 marker. Each volume is Z=24, Y=64, X=64, sampled at XY=0.5 µm and Z=1 µm.
Live examples have five frames at one-minute intervals; each frame has four nuclei.
The label-free training examples have four separate source volumes.

From a BFS terminal, run this single line (quotes also work on Windows):

```text
bfs examples dry-run "{project.parent}" --recipe {recipe}
```

The dry run writes real preprocessing, feature and relevant tracking,
classification or plugin outputs. It uses the supplied reference masks. It does
not run Cellpose or label-free inference, download model weights, train neural
models, or measure biological accuracy. The mitotic/classification teaching data
uses marker classes type_A and type_B, not genuine mitotic annotations.

| File or folder | Purpose |
|---|---|
| `paths_csv/file_list.csv` | Selected source paths, scene 0, channels and frame ranges |
| `configs/processing_parameters.csv` | Complete calibrated parameter CSV with local paths |
| `input/` | Original OME-TIFF volumes, stored with a `.tif` extension |
| `reference_masks/nuclei/` and `reference_masks/cell/` | Known integer instance masks |
| `reference/annotations.csv` | Scene/timepoint/object identities and synthetic classes |
| `example.json` | Provenance, dimensions, asset checksums and limitations |
| `dry_run/` | Exact command logs; sorting also writes selected nuclear centroids |

Read `dry_run_{recipe}.json` or `dry_run_all.json` in the parent folder after the
run. Each report names executed commands, output checks, failures and omitted
model stages. A nonzero exit means the dry run failed. Re-running repeats the
checks and replaces generated outputs; it does not silently reuse batch checkpoints.

To inspect the same data in the GUI, choose this project, import its parameter
CSV, and load its file list. Features and Track already point at reference masks.
For sorting, the first dry run also creates `configs/sorting_parameters.csv` with
actual prediction/centroid inputs; import that CSV for the Plugins exercise.
For label-free recipes, `training/example_preflight/` contains three training
pairs and the exported staging recipe; example_03 is the held-out source.
The tuning example writes nine candidate CSVs without invented scores.

Keep this pack in its generated location: its CSVs have absolute paths for this
machine. Generate a fresh pack at a new location after moving computers. Prepare
refuses to overwrite a project; use a new parent directory for a fresh exercise.

For real acquisitions, follow the corresponding recipe guide and calibrate its
general starter preset on your own channels, sampling and reviewed models. The
example CSV is specific to these generated images. Reference masks are separate
from newly predicted masks, so optional model experiments cannot replace them.
'''
    (project / "README.md").write_text(text, encoding="utf-8", newline="\n")


def prepare_training_examples(request: TrainingExamplesRequest) -> TrainingExamplesResult:
    """Create fresh, host-resolved sample projects without overwriting any project."""
    targets = [request.output_dir / recipe for recipe in request.recipes]
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        return TrainingExamplesResult(
            False, errors=[f"Choose a fresh output directory; already exists: {', '.join(existing)}"]
        )
    projects: list[Path] = []
    for recipe, project in zip(request.recipes, targets, strict=True):
        try:
            project.mkdir(parents=True)
            _write_project(project, recipe)
        except (OSError, ValueError, ImportError) as exc:
            return TrainingExamplesResult(
                False, projects=projects, errors=[f"{recipe}: {exc}; prepare again in a fresh directory."]
            )
        projects.append(project)
    return TrainingExamplesResult(True, projects=projects)


class TrainingExampleCommands:
    """Prepare self-contained example projects and run bounded CPU follow-along checks."""

    def prepare(self, output_dir: str, recipe: str = "all") -> int:
        """Generate example OME-TIFFs, reference masks, annotations, file lists and CSVs."""
        result = prepare_training_examples(TrainingExamplesRequest(Path(output_dir), recipe))
        for project in result.projects:
            print(f"Prepared: {project}")
        for error in result.errors:
            print(f"Error: {error}", file=sys.stderr)
        return 0 if result.success else 1

    def dry_run(self, output_dir: str, recipe: str = "all") -> int:
        """Run and verify CPU stages; neural stages are reported as not run."""
        from bfs2.training.examples_runner import dry_run_training_examples

        result = dry_run_training_examples(TrainingExamplesRequest(Path(output_dir), recipe))
        print(f"Report: {result.report_path}")
        for error in result.errors:
            print(f"Error: {error}", file=sys.stderr)
        return 0 if result.success else 1
