---
modality: 3D fluorescence (confocal / lightsheet)
magnification: 20x–40x
dimensions: 3D (optionally 3D + time)
channels:
  - DAPI or H2B (nuclei)
  - Optional membrane / phenotype channels
sample_type: 3D spheroids and organoids — hollow shell with optional lumen
expected_runtime: M
gpu_required: true
outcome: |
  Per-spheroid wall-thickness metrics (mean / std / min / max), shell vs lumen
  volumes, principal-axis diameters, and per-cell monolayer-vs-multilayer
  classification — exported as a CSV alongside an OME-Zarr volume copied to a
  VAST network share for downstream analysis.
---

# 3D spheroid thickness pipeline with VAST export

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://allencell.github.io/biofile-segmentation/latest/workflows/training/3d-spheroid-thickness-pipeline.html) · [training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html). Live docs site at <https://allencell.github.io/biofile-segmentation/workflows/training/3d-spheroid-thickness-pipeline/> after the next deploy.
<!-- bfs:md-only-banner-end -->

A full pipeline for 3D spheroid and organoid imaging: segment nuclei, extract cell features, run the [`spheroid_thickness_metrics`](../../plugins/spheroid_thickness_metrics.md) postprocess plugin to compute shell-vs-lumen geometry and per-cell monolayer/multilayer classification, then convert the volume to OME-Zarr and copy the result to a VAST network share for downstream analysis.

## What this recipe gives you

- A per-spheroid metrics CSV (`<scene>_spheroid_metrics.csv`) with the ~40 columns documented in the [spheroid_thickness_metrics column reference](../../plugins/spheroid_thickness_metrics.md): solid / lumen / shell volumes, equivalent-sphere diameters, principal-axis diameters, and surface-normal thickness statistics.
- A 3D classification volume (`<scene>_classification.tif`) labelling exterior (1), lumen (2) and shell (3..n) so a reviewer can drop the result straight into napari and validate the geometry.
- A per-cell `frac_both` metric distinguishing monolayer cells (touching a single bounding surface) from multilayer cells (between two surfaces) — useful for characterising shell maturation across timepoints.
- An OME-Zarr export of the preprocessed volume copied to your VAST share, with a manifest YAML alongside it for provenance.

## Sample expectations

| Field | Expected |
|---|---|
| File format | ND2, CZI, or OME-TIFF |
| Voxel size | 0.27 µm XY × 0.5 µm Z typical (auto-detected from OME metadata) |
| Channels | At least one nuclear marker; membrane / phenotype channels optional |
| Sample geometry | Closed 3D shell with optional lumen (organoid, spheroid, cyst) |
| Mounting | Z-range must capture the full polar extent of the sphere |

## Starter configuration

`configs/3d-spheroid-thickness-pipeline.csv` enables:

- `pp_plugins = spheroid_thickness` and the plugin's tuned defaults (`theta_bins = 181`, `phi_bins = 360`, `min_cell_contact_voxels = 3`).
- `seg_diameter = 28` — typical for 40x spinning-disk; bump to 18–22 for 20x air.
- `seg_min_size = 150` — lifts background out of the shell once the nuclei are dense.
- `post_network_base = \\vast.example.com\share\zarr_outputs` — the VAST UNC the postprocess stage copies the OME-Zarr to. Replace with your share, or leave blank to skip the network copy.

Open the CSV in a spreadsheet to tune `theta_bins` / `phi_bins` for higher angular resolution (cost: longer runtime and larger PNG outputs), or `min_cell_contact_voxels` to change how aggressive the monolayer / multilayer classifier is.

## GUI walkthrough

1. **Project Root** — point at the project directory; the GUI seeds `configs/processing_parameters.csv` from the bundled CSV.
2. **Load Data** — pick the spheroid file, set voxel sizes (auto-detected from OME-TIFF when present; override `voxel_xy_um` / `voxel_z_um` if metadata is missing), and mark the nuclear channel.
3. **Preprocess** — leave `blackref_enabled = True` and the rest at defaults; spheroid acquisitions don't usually need denoise or z-attenuation.
4. **Segment** — Cellpose 4 (`cpsam`), 3D method, diameter 28, `seg_min_size = 150`. Run on a single timepoint and verify the shell is recovered before scaling up.
5. **Features** — enable intensity, shape and texture features; texture matters for picking out membrane vs cytoplasm signal in the per-cell metrics.
6. **Classify** — skip unless you have a trained classifier; the bundled CSV ships with `class_enabled = False`. To enable, set `class_enabled = True` and point `class_model` at your model.
7. **Track** — skip for single-timepoint acquisitions. For 3D + time, set `track_enabled = True` and consult the [40x spinning-disk recipe](40x-spinning-disk-seg-track.md) for tracking parameters.
8. **Plugins** — enable `spheroid_thickness`. Confirm the auto-detected voxel spacing in the plugin sidebar matches your file. Leave the angular-bin defaults unless your samples need very high curvature resolution.
9. **Postprocess** — set `post_network_base` to your VAST UNC (e.g. `\\vast.example.com\share\zarr_outputs`). The postprocess stage runs OME-Zarr conversion locally, then `copy_to_network()` mirrors the result to the share with a manifest YAML.
10. **Save Parameters** and run the rest of the dataset via `bfs batch`.

## CLI alternative

```bash
bfs batch \
  docs/workflows/training/configs/3d-spheroid-thickness-pipeline.csv \
  /path/to/project/paths_csv/file_list.csv \
  --output-dir /path/to/project \
  --network-base '\\vast.example.com\share\zarr_outputs' \
  --stages preprocess,segment,features,plugins,postprocess \
  --gpu
```

The `--network-base` flag overrides the CSV's `post_network_base` for ad-hoc runs (e.g. when copying to a scratch share for one-off validation).

## Verification checklist

- [ ] `plugin_outputs/spheroid_thickness/<scene>_spheroid_metrics.csv` exists with one row per spheroid label and non-zero `solid_volume_um3`.
- [ ] `lumen_fraction` is populated (non-NaN) for every spheroid where you expect a lumen by eye in the raw data.
- [ ] `<scene>_classification.tif` opens in napari and shows three label values (1 = exterior, 2 = lumen, 3+ = shell).
- [ ] `frac_both` per cell is plausible for the sample — typically 0.05–0.30 for an early-stage shell, climbing toward 0.5 as the wall thickens to multilayer.
- [ ] The VAST share contains a new `<scene>.zarr` directory plus `manifests/<scene>.yaml`. The manifest's `network_base_path` field matches your `post_network_base`.

## Common pitfalls

- **No lumen detected.** The shell is so thin that `binary_fill_holes` returns the same voxel set — `lumen_fraction` is 0. Bump `seg_min_size` to 250+ to drop dim shell fragments, or fall back to a manual XY hull fill before the plugin runs.
- **Voxel size wrong.** Spheroid metrics are physical-units-aware; if `voxel_xy_um` / `voxel_z_um` are stale from an earlier file, you'll see plausible-but-shifted diameters. Always re-run **Load Data** when switching files unless OME metadata is present.
- **VAST share unmounted on the runner.** `copy_to_network` raises a clear error if the UNC isn't reachable. Either map / SMB-mount the share on the GPU host first, or set `post_network_base` blank and skip the network copy (the local OME-Zarr still gets written under `<output-dir>/zarr/`).
- **Spherical-bin grid too coarse.** For very high-curvature samples (small spheroids with deep invaginations), bump `theta_bins` to 361 and `phi_bins` to 721. Runtime scales linearly with the bin count; PNG output sizes grow as well.

## Next steps

- See the [`spheroid_thickness_metrics` column reference](../../plugins/spheroid_thickness_metrics.md) for the full output schema, including the surface-normal thickness statistics not summarised here.
- Authoring a custom postprocess plugin is documented in the [Plugin System](../../PLUGINS.md) guide.
- For an alternative live-cell tracking flow without the spheroid plugin, see the [40x spinning-disk recipe](40x-spinning-disk-seg-track.md).
